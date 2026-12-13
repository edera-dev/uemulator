//! Pixels and bytes in and out of resources: the device's `WriteResource`/`ReadResource` and
//! the stream's `RESOURCE_INLINE_WRITE`. Data is packed (rows of whole blocks, no padding); the
//! conversions between the guest's layout and GL's are `format_table`'s.
//!
//! Texture reads are asynchronous: `readPixels` into a pixel-pack buffer, a fence, and the bytes
//! fetched with `getBufferSubData` on a later poll once the fence passed. WebGL2 cannot wait,
//! and a synchronous `readPixels` would stall the render worker on the GPU.

use super::format_table::{Readback, Upload};
use super::pixels;
use super::resource::{Attachment, FramebufferKey, Storage};
use super::{Pending, Region, Renderer, TextureRead};
use crate::decode::TransferBox;
use crate::gl::{Gl, constants as gl};
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

/// The texture unit uploads bind to. Draws rebind every unit they use, through the cache.
const UPLOAD_UNIT: u32 = 0;

/// How a box of a texture level is packed: bytes of a row of blocks, rows a layer, layers.
#[derive(Clone, Copy, Debug)]
struct Packing {
    row_bytes: usize,
    rows: usize,
    layers: usize,
}

impl Packing {
    fn layer_bytes(&self) -> usize {
        self.row_bytes * self.rows
    }

    fn total(&self) -> usize {
        self.layer_bytes() * self.layers
    }
}

impl<G: Gl> Renderer<G> {
    /// Checks `region` against the level and says how its bytes are packed.
    fn texture_packing(&self, resource: u32, level: u32, region: &Region) -> Option<Packing> {
        let found = self.resources.get(&resource)?;
        let info = found.format?;
        if level >= found.levels {
            return None;
        }
        let (width, height, layers) = found.level_extent(level);
        let block = info.block_size;
        // Compressed boxes may run to the end of the last whole block.
        let align = |size: u32| size.div_ceil(block) * block;
        let within = |start: u32, length: u32, limit: u32| {
            start.checked_add(length).is_some_and(|end| end <= limit) && length > 0
        };
        if !within(region.x, region.width, align(width))
            || !within(region.y, region.height, align(height))
            || !within(region.z, region.depth, layers)
        {
            return None;
        }
        Some(Packing {
            row_bytes: region.width.div_ceil(block) as usize * info.block_bytes as usize,
            rows: region.height.div_ceil(block) as usize,
            layers: region.depth as usize,
        })
    }

    pub(crate) fn write_resource(&mut self, id: u32, level: u32, region: Region, data: &[u8]) {
        let Some(resource) = self.resources.get_mut(&id) else {
            return;
        };
        if let Storage::Buffer { shadow, buffer, .. } = &mut resource.storage {
            let start = region.x as usize;
            let length = (region.width as usize).min(data.len());
            let Some(end) = start.checked_add(length).filter(|&end| end <= shadow.len()) else {
                self.log(format_args!("write past the end of buffer {id}"));
                return;
            };
            shadow[start..end].copy_from_slice(&data[..length]);
            if *buffer != 0 {
                self.gl.bind_buffer(gl::COPY_WRITE_BUFFER, *buffer);
                self.gl
                    .buffer_sub_data(gl::COPY_WRITE_BUFFER, start as u32, &data[..length]);
                self.gl.bind_buffer(gl::COPY_WRITE_BUFFER, 0);
            }
            resource.buffer_changed(start, end);
            return;
        }
        let Some(packing) = self.texture_packing(id, level, &region) else {
            self.log(format_args!(
                "write to resource {id} level {level} outside it: {region:?}"
            ));
            return;
        };
        if data.len() < packing.total() {
            self.log(format_args!(
                "write to resource {id}: {} bytes for a box of {}",
                data.len(),
                packing.total()
            ));
            return;
        }
        let resource = &self.resources[&id];
        let (Some(info), Some(texture), Some(target)) = (
            resource.format,
            resource.texture(),
            resource.texture_target(),
        ) else {
            self.log_once(
                "write-unsupported",
                format_args!("writes to resources without a GL texture are dropped"),
            );
            return;
        };
        let (level_width, level_height, _) = resource.level_extent(level);
        // What GL takes: the box clipped to the level (only compressed boxes reach past it).
        let width = region.width.min(level_width - region.x);
        let height = region.height.min(level_height - region.y);
        let mut converted = Vec::new();
        for layer in 0..packing.layers {
            let bytes = &data[layer * packing.layer_bytes()..(layer + 1) * packing.layer_bytes()];
            converted.extend_from_slice(&convert_upload(
                info.upload,
                bytes,
                &packing,
                region.width,
                width,
                height,
            ));
        }
        self.state
            .bind_texture(&mut self.gl, UPLOAD_UNIT, target, texture);
        self.state
            .pixel_store(&mut self.gl, gl::UNPACK_ALIGNMENT, 1);
        self.state
            .pixel_store(&mut self.gl, gl::UNPACK_ROW_LENGTH, 0);
        self.state
            .pixel_store(&mut self.gl, gl::UNPACK_IMAGE_HEIGHT, 0);
        let (format, data_type) = (info.upload_format, info.upload_type);
        match target {
            gl::TEXTURE_2D => self.gl.tex_sub_image_2d(
                gl::TEXTURE_2D,
                level,
                region.x,
                region.y,
                width,
                height,
                format,
                data_type,
                &converted,
            ),
            gl::TEXTURE_CUBE_MAP => {
                let face_bytes = converted.len() / packing.layers.max(1);
                for (index, face) in converted.chunks_exact(face_bytes.max(1)).enumerate() {
                    self.gl.tex_sub_image_2d(
                        gl::TEXTURE_CUBE_MAP_POSITIVE_X + region.z + index as u32,
                        level,
                        region.x,
                        region.y,
                        width,
                        height,
                        format,
                        data_type,
                        face,
                    );
                }
            }
            _ => self.gl.tex_sub_image_3d(
                target,
                level,
                region.x,
                region.y,
                region.z,
                width,
                height,
                region.depth,
                format,
                data_type,
                &converted,
            ),
        }
    }

    pub(crate) fn read_resource(
        &mut self,
        id: u32,
        level: u32,
        region: Region,
        token: u64,
        bytes: usize,
    ) {
        let zeros = |bytes| Pending::Ready {
            token,
            data: vec![0; bytes],
        };
        let Some(resource) = self.resources.get(&id) else {
            self.pending.push_back(zeros(bytes));
            return;
        };
        if resource.is_buffer() {
            self.pending.push_back(Pending::BufferRead {
                token,
                resource: id,
                offset: region.x as usize,
                bytes,
            });
            return;
        }
        let readback = resource.format.map(|info| info.readback);
        let Some(Readback::Color {
            read_format,
            read_type,
            canonical,
            guest,
        }) = readback
        else {
            self.log_once(
                "read-unsupported",
                format_args!(
                    "readback of resource {id}'s format is not supported; the guest reads zeros"
                ),
            );
            self.pending.push_back(zeros(bytes));
            return;
        };
        let Some(packing) = self.texture_packing(id, level, &region) else {
            self.pending.push_back(zeros(bytes));
            return;
        };
        let pixels_per_layer = region.width as usize * region.height as usize;
        let layer_bytes = pixels_per_layer * usize::from(canonical.bytes);
        let staging_bytes = layer_bytes * packing.layers;
        let staging = self.gl.create_buffer();
        if staging == 0 {
            self.pending.push_back(zeros(bytes));
            return;
        }
        self.gl.bind_buffer(gl::PIXEL_PACK_BUFFER, staging);
        self.gl
            .buffer_data_size(gl::PIXEL_PACK_BUFFER, staging_bytes as u32, gl::STREAM_READ);
        self.state.pixel_store(&mut self.gl, gl::PACK_ALIGNMENT, 1);
        self.state.pixel_store(&mut self.gl, gl::PACK_ROW_LENGTH, 0);
        let mut complete = true;
        for layer in 0..packing.layers {
            let key = FramebufferKey::color(Attachment {
                resource: id,
                level,
                layer: region.z + layer as u32,
            });
            let Some(framebuffer) = self.framebuffer(&key) else {
                complete = false;
                break;
            };
            self.state
                .bind_framebuffer(&mut self.gl, gl::READ_FRAMEBUFFER, framebuffer);
            self.gl.read_buffer(gl::COLOR_ATTACHMENT0);
            self.gl.read_pixels_to_pack_buffer(
                region.x,
                region.y,
                region.width,
                region.height,
                read_format,
                read_type,
                (layer * layer_bytes) as u32,
            );
        }
        self.gl.bind_buffer(gl::PIXEL_PACK_BUFFER, 0);
        if !complete {
            self.gl.delete_buffer(staging);
            self.pending.push_back(zeros(bytes));
            return;
        }
        let sync = self.gl.fence_sync();
        self.gl.flush();
        self.pending
            .push_back(Pending::TextureRead(Box::new(TextureRead {
                token,
                bytes,
                staging,
                sync,
                staging_bytes,
                canonical,
                guest,
                polls: 0,
            })));
    }

    /// The bytes of a finished texture read, in the guest's layout and exactly as many as it
    /// asked for (zeros past what was read, or for all of it when the fence failed).
    pub(crate) fn finish_texture_read(&mut self, read: &TextureRead, signaled: bool) -> Vec<u8> {
        let mut data = if signaled {
            let mut canonical = vec![0u8; read.staging_bytes];
            self.gl.bind_buffer(gl::COPY_READ_BUFFER, read.staging);
            self.gl
                .get_buffer_sub_data(gl::COPY_READ_BUFFER, 0, &mut canonical);
            self.gl.bind_buffer(gl::COPY_READ_BUFFER, 0);
            pixels::repack(&read.canonical, &read.guest, &canonical)
        } else {
            Vec::new()
        };
        data.resize(read.bytes, 0);
        self.gl.delete_buffer(read.staging);
        if read.sync != 0 {
            self.gl.delete_sync(read.sync);
        }
        data
    }

    /// `bytes` of a buffer's CPU copy from `offset`, zeros past its end.
    pub(crate) fn buffer_bytes(&self, resource: u32, offset: usize, bytes: usize) -> Vec<u8> {
        let mut data = vec![0u8; bytes];
        if let Some(shadow) = self
            .resources
            .get(&resource)
            .and_then(|found| found.shadow())
        {
            let start = offset.min(shadow.len());
            let end = offset.saturating_add(bytes).min(shadow.len());
            data[..end - start].copy_from_slice(&shadow[start..end]);
        }
        data
    }

    /// `RESOURCE_INLINE_WRITE`: like a device write, but with the guest's strides (0 meaning
    /// packed) and data that may be shorter than the box claims.
    pub(crate) fn inline_write(&mut self, transfer: &TransferBox, data: &[u8]) {
        let region = Region {
            x: transfer.region.x,
            y: transfer.region.y,
            z: transfer.region.z,
            width: transfer.region.width,
            height: transfer.region.height,
            depth: transfer.region.depth,
        };
        let Some(resource) = self.resources.get(&transfer.resource) else {
            return;
        };
        if resource.is_buffer() {
            let length = (region.width as usize).min(data.len());
            self.write_resource(transfer.resource, 0, region, &data[..length]);
            return;
        }
        let Some(packing) = self.texture_packing(transfer.resource, transfer.level, &region) else {
            self.log(format_args!(
                "inline write outside resource {}",
                transfer.resource
            ));
            return;
        };
        let stride = if transfer.stride == 0 {
            packing.row_bytes
        } else {
            transfer.stride as usize
        };
        let layer_stride = if transfer.layer_stride == 0 {
            stride * packing.rows
        } else {
            transfer.layer_stride as usize
        };
        let mut packed = Vec::with_capacity(packing.total());
        for layer in 0..packing.layers {
            for row in 0..packing.rows {
                let start = layer
                    .checked_mul(layer_stride)
                    .and_then(|at| at.checked_add(row.checked_mul(stride)?));
                let Some(bytes) =
                    start.and_then(|start| data.get(start..start.checked_add(packing.row_bytes)?))
                else {
                    self.log(format_args!(
                        "inline write to resource {} has {} bytes, too few for its box",
                        transfer.resource,
                        data.len()
                    ));
                    return;
                };
                packed.extend_from_slice(bytes);
            }
        }
        self.write_resource(transfer.resource, transfer.level, region, &packed);
    }
}

/// One layer of guest bytes as `texSubImage` takes them. `box_width` is the guest's box width
/// (for compressed rows), `width` and `height` what GL is given.
fn convert_upload(
    upload: Upload,
    bytes: &[u8],
    packing: &Packing,
    box_width: u32,
    width: u32,
    height: u32,
) -> Vec<u8> {
    match upload {
        Upload::Direct => bytes.to_vec(),
        Upload::Repack { from, to } => pixels::repack(&from, &to, bytes),
        Upload::RotateDepthStencil => pixels::rotate_depth_stencil(bytes, true),
        Upload::Depth24Low => pixels::depth24_low_to_gl(bytes),
        Upload::Depth24High => pixels::depth24_high_to_gl(bytes),
        Upload::Rgtc { channels, signed } => {
            let channels = usize::from(channels);
            let blocks_wide = box_width.div_ceil(pixels::RGTC_BLOCK) as usize;
            let decoded = pixels::decode_rgtc(bytes, blocks_wide, packing.rows, channels, signed);
            let decoded_row = blocks_wide * pixels::RGTC_BLOCK as usize * channels;
            let kept_row = width as usize * channels;
            decoded
                .chunks_exact(decoded_row.max(1))
                .take(height as usize)
                .flat_map(|row| &row[..kept_row.min(row.len())])
                .copied()
                .collect()
        }
    }
}
