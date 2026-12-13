//! `BLIT` and `RESOURCE_COPY_REGION`, both through `blitFramebuffer` one layer at a time, and
//! buffer copies through `copyBufferSubData` plus the CPU copy.
//!
//! What `blitFramebuffer` cannot do on GLES 3.0 is skipped with a log line: sources it cannot
//! attach (formats that are not colour-renderable, such as luminance or snorm), scaled depth or
//! stencil, and copies between integer and float formats. Mesa uses blits mostly for mipmap
//! generation, resolves and `glBlitFramebuffer`, which all fit.

use super::Renderer;
use super::context::SubContext;
use super::format_table::FormatInfo;
use super::resource::{Attachment, FramebufferKey, Storage};
use crate::decode::{Blit, BlitSurface, CopyRegion};
use crate::gl::{Gl, constants as gl};

/// `PIPE_MASK_*` in a blit's mask.
const MASK_COLOR: u8 = 0x0f;
const MASK_DEPTH: u8 = 0x10;
const MASK_STENCIL: u8 = 0x20;
/// `PIPE_TEX_FILTER_LINEAR`.
const FILTER_LINEAR: u8 = 1;

/// One side of a copy: which image, and the rectangle as GL corners.
struct Side {
    resource: u32,
    level: u32,
    first_layer: u32,
    corners: [i32; 4],
}

fn key_for(format: &FormatInfo, attachment: Attachment) -> FramebufferKey {
    if format.is_depth_or_stencil() {
        FramebufferKey::depth_stencil(attachment)
    } else {
        FramebufferKey::color(attachment)
    }
}

/// Gallium boxes are signed: a negative width or height flips the copy.
fn corners(surface: &BlitSurface) -> [i32; 4] {
    let region = &surface.region;
    let (x, y) = (region.x as i32, region.y as i32);
    [
        x,
        y,
        x.wrapping_add(region.width as i32),
        y.wrapping_add(region.height as i32),
    ]
}

impl<G: Gl> Renderer<G> {
    pub(crate) fn blit(&mut self, sub: &SubContext, blit: &Blit) {
        if blit.render_condition_enable && self.render_condition_skips_for_blit(sub) {
            return;
        }
        if blit.alpha_blend {
            self.log_once(
                "blit-alpha-blend",
                format_args!("blits with blending are done without it"),
            );
        }
        let layers = blit
            .source
            .region
            .depth
            .min(blit.destination.region.depth)
            .max(1);
        let source = Side {
            resource: blit.source.resource,
            level: blit.source.level,
            first_layer: blit.source.region.z,
            corners: corners(&blit.source),
        };
        let destination = Side {
            resource: blit.destination.resource,
            level: blit.destination.level,
            first_layer: blit.destination.region.z,
            corners: corners(&blit.destination),
        };
        if blit.scissor_enable {
            let scissor = blit.scissor;
            self.state
                .set_capability(&mut self.gl, gl::SCISSOR_TEST, true);
            self.state.scissor(
                &mut self.gl,
                [
                    i32::from(scissor.min_x),
                    i32::from(scissor.min_y),
                    i32::from(scissor.max_x.saturating_sub(scissor.min_x)),
                    i32::from(scissor.max_y.saturating_sub(scissor.min_y)),
                ],
            );
        } else {
            self.state
                .set_capability(&mut self.gl, gl::SCISSOR_TEST, false);
        }
        self.copy_layers(
            &source,
            &destination,
            layers,
            blit.mask,
            blit.filter == FILTER_LINEAR,
        );
    }

    fn render_condition_skips_for_blit(&mut self, sub: &SubContext) -> bool {
        let Some((handle, condition)) = sub.render_condition else {
            return false;
        };
        let Some(super::context::StateObject::Query(query)) = sub.objects.get(&handle) else {
            return false;
        };
        query
            .available_result(&mut self.gl)
            .is_some_and(|result| (result != 0) == condition)
    }

    pub(crate) fn copy_region(&mut self, copy: &CopyRegion) {
        let source_is_buffer = self
            .resources
            .get(&copy.source_resource)
            .is_some_and(|found| found.is_buffer());
        if source_is_buffer {
            self.copy_buffer(copy);
            return;
        }
        let region = copy.source_region;
        let source = Side {
            resource: copy.source_resource,
            level: copy.source_level,
            first_layer: region.z,
            corners: [
                region.x as i32,
                region.y as i32,
                region.x.wrapping_add(region.width) as i32,
                region.y.wrapping_add(region.height) as i32,
            ],
        };
        let destination = Side {
            resource: copy.destination_resource,
            level: copy.destination_level,
            first_layer: copy.destination_z,
            corners: [
                copy.destination_x as i32,
                copy.destination_y as i32,
                copy.destination_x.wrapping_add(region.width) as i32,
                copy.destination_y.wrapping_add(region.height) as i32,
            ],
        };
        // A copy is raw and unscissored.
        self.state
            .set_capability(&mut self.gl, gl::SCISSOR_TEST, false);
        let mask = MASK_COLOR | MASK_DEPTH | MASK_STENCIL;
        self.copy_layers(&source, &destination, region.depth.max(1), mask, false);
    }

    fn copy_layers(
        &mut self,
        source: &Side,
        destination: &Side,
        layers: u32,
        mask: u8,
        linear: bool,
    ) {
        let formats = (
            self.resources
                .get(&source.resource)
                .and_then(|found| found.format),
            self.resources
                .get(&destination.resource)
                .and_then(|found| found.format),
        );
        let (Some(source_format), Some(destination_format)) = formats else {
            return;
        };
        if source_format.is_depth_or_stencil() != destination_format.is_depth_or_stencil()
            || source_format.color_type() != destination_format.color_type()
        {
            self.log_once(
                "blit-formats",
                format_args!(
                    "blits between depth and colour or integer and float formats are not supported"
                ),
            );
            return;
        }
        let mut bits = 0;
        if source_format.is_depth_or_stencil() {
            if mask & MASK_DEPTH != 0
                && !matches!(source_format.aspect, super::format_table::Aspect::Stencil)
            {
                bits |= gl::DEPTH_BUFFER_BIT;
            }
            if mask & MASK_STENCIL != 0
                && source_format.has_stencil()
                && destination_format.has_stencil()
            {
                bits |= gl::STENCIL_BUFFER_BIT;
            }
        } else if mask & MASK_COLOR != 0 {
            bits |= gl::COLOR_BUFFER_BIT;
        }
        if bits == 0 {
            return;
        }
        // GLES allows only nearest filtering for depth, stencil and integers.
        let filter = if linear
            && bits == gl::COLOR_BUFFER_BIT
            && source_format.color_type() == Some(super::format_table::ColorType::Float)
        {
            gl::LINEAR
        } else {
            gl::NEAREST
        };
        for layer in 0..layers {
            let source_key = key_for(
                &source_format,
                Attachment {
                    resource: source.resource,
                    level: source.level,
                    layer: source.first_layer + layer,
                },
            );
            let destination_key = key_for(
                &destination_format,
                Attachment {
                    resource: destination.resource,
                    level: destination.level,
                    layer: destination.first_layer + layer,
                },
            );
            let (Some(read), Some(draw)) = (
                self.framebuffer(&source_key),
                self.framebuffer(&destination_key),
            ) else {
                self.log_once(
                    "blit-attach",
                    format_args!(
                        "a blit names a level, layer or format the host cannot attach; skipped"
                    ),
                );
                return;
            };
            self.state
                .bind_framebuffer(&mut self.gl, gl::READ_FRAMEBUFFER, read);
            self.state
                .bind_framebuffer(&mut self.gl, gl::DRAW_FRAMEBUFFER, draw);
            if bits & gl::COLOR_BUFFER_BIT != 0 {
                self.gl.read_buffer(gl::COLOR_ATTACHMENT0);
            }
            self.gl
                .blit_framebuffer(source.corners, destination.corners, bits, filter);
        }
    }

    fn copy_buffer(&mut self, copy: &CopyRegion) {
        self.upload_buffers();
        let source_offset = copy.source_region.x as usize;
        let destination_offset = copy.destination_x as usize;
        let length = copy.source_region.width as usize;
        let (Some(source), Some(destination)) = (
            self.resources.get(&copy.source_resource),
            self.resources.get(&copy.destination_resource),
        ) else {
            return;
        };
        let in_bounds = |offset: usize, size: u32| {
            offset
                .checked_add(length)
                .is_some_and(|end| end <= size as usize)
        };
        if !destination.is_buffer()
            || !in_bounds(source_offset, source.description.width)
            || !in_bounds(destination_offset, destination.description.width)
        {
            self.log(format_args!("buffer copy out of bounds"));
            return;
        }
        let (Some(source_buffer), Some(destination_buffer)) =
            (source.buffer(), destination.buffer())
        else {
            return;
        };
        let bytes = source
            .shadow()
            .map(|shadow| shadow[source_offset..source_offset + length].to_vec());
        if let Some(bytes) = bytes
            && let Some(destination) = self.resources.get_mut(&copy.destination_resource)
        {
            if let Storage::Buffer { shadow, .. } = &mut destination.storage {
                shadow[destination_offset..destination_offset + length].copy_from_slice(&bytes);
            }
            destination.buffer_changed(destination_offset, destination_offset + length);
        }
        self.gl.bind_buffer(gl::COPY_READ_BUFFER, source_buffer);
        self.gl
            .bind_buffer(gl::COPY_WRITE_BUFFER, destination_buffer);
        self.gl.copy_buffer_sub_data(
            gl::COPY_READ_BUFFER,
            gl::COPY_WRITE_BUFFER,
            source_offset as u32,
            destination_offset as u32,
            length as u32,
        );
        self.gl.bind_buffer(gl::COPY_READ_BUFFER, 0);
        self.gl.bind_buffer(gl::COPY_WRITE_BUFFER, 0);
    }
}
