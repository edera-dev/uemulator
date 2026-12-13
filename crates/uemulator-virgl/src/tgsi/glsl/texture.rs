//! Texture instructions. TGSI packs a lookup's coordinate, layer, depth reference, bias or LOD
//! into one vector, laid out per target (Gallium's `tgsi.rst`, "Texture Sampling and Texture
//! Formats"); GLSL ES 3.00 wants them as separate arguments of a function chosen by sampler
//! type, and lacks some targets altogether:
//!
//! - 1D textures are 2D textures one texel high, sampled at t = 0.5 (virglrenderer does the
//!   same on GLES), so 1D arrays are 2D arrays.
//! - Rectangle textures are 2D textures whose coordinates the shader normalises by
//!   `textureSize`, so the renderer never needs `GL_TEXTURE_RECTANGLE`.
//! - Cube map arrays, multisample textures and texture buffers are GLES 3.1 and 3.2: refused.
//!
//! Both dialects use these emulations, so the renderer creates textures the same way for both.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::key::{SamplerSwizzle, TextureSwizzle};
use super::super::names::{File, Opcode, ReturnType, TextureTarget};
use super::super::parse::Instruction;
use super::super::{Error, Stage};
use super::{
    Helper, Kind, MAX_SAMPLER_VIEWS, SamplerUse, Translator, mask_channels, swizzle_suffix,
    type_name, unwrap,
};

/// One argument channel of a GLSL lookup: a channel of TGSI's coordinate operand, or the
/// filler that turns a 1D lookup into a 2D one (t = 0.5 to sample, texel row 0 to fetch).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Channel(u8),
    Filler,
}

/// What `textureSize` returns for the GLSL sampler, and how TGSI's (width, height, depth or
/// layers) come out of it.
#[derive(Clone, Copy)]
enum Size {
    Width,
    WidthHeight,
    WidthHeightDepth,
    /// A 1D array: (width, 1, layers) as a 2D array.
    WidthLayers,
}

struct Shape {
    /// After `sampler`, `isampler` or `usampler`.
    sampler: &'static str,
    coordinates: &'static [Part],
    /// `texelFetch` coordinates, if the sampler type has `texelFetch`.
    fetch: Option<&'static [Part]>,
    /// TGSI channels of a gradient, and the GLSL gradient's width.
    gradient_channels: usize,
    gradient_width: usize,
    size: Size,
    /// Unnormalised coordinates.
    rectangle: bool,
    /// Width of a texel offset; 0 where GLSL ES 3.00 has no offset form.
    offset_width: usize,
}

use Part::{Channel as C, Filler};

const XY: &[Part] = &[C(0), C(1)];
const XYZ: &[Part] = &[C(0), C(1), C(2)];
const XYZW: &[Part] = &[C(0), C(1), C(2), C(3)];
const X_FILLER: &[Part] = &[C(0), Filler];
const X_FILLER_Y: &[Part] = &[C(0), Filler, C(1)];
const X_FILLER_Z: &[Part] = &[C(0), Filler, C(2)];
const X_FILLER_YZ: &[Part] = &[C(0), Filler, C(1), C(2)];

fn shape(target: TextureTarget) -> Result<Shape, Error> {
    use TextureTarget as T;
    let shape = |sampler, coordinates, fetch, gradient_channels, gradient_width, size| Shape {
        sampler,
        coordinates,
        fetch,
        gradient_channels,
        gradient_width,
        size,
        rectangle: false,
        offset_width: if gradient_width == 3 { 3 } else { 2 },
    };
    Ok(match target {
        T::OneD => shape("2D", X_FILLER, Some(X_FILLER), 1, 2, Size::Width),
        T::TwoD => shape("2D", XY, Some(XY), 2, 2, Size::WidthHeight),
        T::Rect => Shape {
            rectangle: true,
            ..shape("2D", XY, Some(XY), 2, 2, Size::WidthHeight)
        },
        T::ThreeD => shape("3D", XYZ, Some(XYZ), 3, 3, Size::WidthHeightDepth),
        T::Cube => Shape {
            offset_width: 0,
            ..shape("Cube", XYZ, None, 3, 3, Size::WidthHeight)
        },
        T::Shadow1D => shape("2DShadow", X_FILLER_Z, None, 1, 2, Size::Width),
        T::Shadow2D => shape("2DShadow", XYZ, None, 2, 2, Size::WidthHeight),
        T::ShadowRect => Shape {
            rectangle: true,
            ..shape("2DShadow", XYZ, None, 2, 2, Size::WidthHeight)
        },
        T::OneDArray => shape(
            "2DArray",
            X_FILLER_Y,
            Some(X_FILLER_Y),
            1,
            2,
            Size::WidthLayers,
        ),
        T::TwoDArray => shape("2DArray", XYZ, Some(XYZ), 2, 2, Size::WidthHeightDepth),
        T::Shadow1DArray => shape("2DArrayShadow", X_FILLER_YZ, None, 1, 2, Size::WidthLayers),
        T::Shadow2DArray => shape("2DArrayShadow", XYZW, None, 2, 2, Size::WidthHeightDepth),
        T::ShadowCube => Shape {
            offset_width: 0,
            ..shape("CubeShadow", XYZW, None, 3, 3, Size::WidthHeight)
        },
        T::CubeArray | T::ShadowCubeArray => {
            return Err(Error::Unsupported("cube map arrays (GLSL ES 3.20)".into()));
        }
        T::TwoDMultisample | T::TwoDArrayMultisample => {
            return Err(Error::Unsupported(
                "multisample textures (GLSL ES 3.10)".into(),
            ));
        }
        T::Buffer => return Err(Error::Unsupported("texture buffers (GLSL ES 3.20)".into())),
        T::Unknown => {
            return Err(Error::Invalid(
                "a texture instruction without a target".into(),
            ));
        }
    })
}

/// The GLSL type of a sampler uniform.
pub(super) fn sampler_type(
    target: TextureTarget,
    return_type: ReturnType,
) -> Result<String, Error> {
    let shape = shape(target)?;
    let prefix = match return_type {
        ReturnType::SignedInt => "i",
        ReturnType::UnsignedInt => "u",
        _ => "",
    };
    if !prefix.is_empty() && target.is_shadow() {
        return Err(Error::Invalid(
            "a shadow lookup on an integer texture".into(),
        ));
    }
    Ok(format!("{prefix}sampler{}", shape.sampler))
}

/// `<prefix>_swizzle<slot>`: applies a view swizzle with constant channels to a whole colour.
pub(super) fn swizzle_function(
    prefix: &str,
    slot: u32,
    return_type: ReturnType,
    swizzle: SamplerSwizzle,
) -> String {
    let (glsl_type, zero, one) = match return_type {
        ReturnType::SignedInt => ("ivec4", "0", "1"),
        ReturnType::UnsignedInt => ("uvec4", "0u", "1u"),
        _ => ("vec4", "0.0", "1.0"),
    };
    let channels: Vec<String> = swizzle
        .0
        .iter()
        .map(|channel| match channel {
            TextureSwizzle::Red => "color.x".into(),
            TextureSwizzle::Green => "color.y".into(),
            TextureSwizzle::Blue => "color.z".into(),
            TextureSwizzle::Alpha => "color.w".into(),
            TextureSwizzle::Zero => zero.into(),
            TextureSwizzle::One => one.into(),
        })
        .collect();
    format!(
        "{glsl_type} {prefix}_swizzle{slot}({glsl_type} color)\n{{\n    return {glsl_type}({});\n}}\n",
        channels.join(", ")
    )
}

impl Translator<'_> {
    pub(super) fn texture(&mut self, instruction: &Instruction) -> Result<(), Error> {
        use Opcode as O;
        let opcode = instruction.opcode;
        match opcode {
            O::Lodq => {
                return Err(Error::Unsupported(
                    "LODQ (textureQueryLod is desktop GL 4.0)".into(),
                ));
            }
            O::Tg4 => {
                return Err(Error::Unsupported(
                    "TG4 (textureGather is GLSL ES 3.10)".into(),
                ));
            }
            O::Tex2 | O::Txl2 => {
                return Err(Error::Unsupported(format!(
                    "{} (cube map arrays and shadow cube LODs are GLSL ES 3.20)",
                    opcode.name()
                )));
            }
            _ => {}
        }
        let target = instruction
            .texture
            .ok_or_else(|| Error::Invalid("a texture instruction without a target".into()))?;
        let shape = shape(target)?;
        let sampler_operand = match opcode {
            O::Txd => 3,
            O::Txb2 => 2,
            _ => 1,
        };
        let slot = self.sampler_slot(instruction, sampler_operand)?;
        let return_type = self
            .sampler_views
            .get(&slot)
            .map_or(ReturnType::Float, |&(_, return_type)| return_type);
        let destination = &instruction.destinations[0];
        let channels = mask_channels(destination.write_mask);
        let needs_level_count = opcode == O::Txq && destination.write_mask & 0b1000 != 0;
        self.use_sampler(slot, target, return_type, needs_level_count)?;
        let name = format!("{}_samp{slot}", self.prefix);

        if opcode == O::Txq {
            let lod = if shape.rectangle {
                "0".into()
            } else {
                self.source(&instruction.sources[0], Kind::Int, &[0])?
            };
            let size = format!("textureSize({name}, {})", unwrap(&lod));
            let levels = if needs_level_count {
                format!("{name}_levels")
            } else {
                "0".into()
            };
            let full = match shape.size {
                Size::Width => format!("ivec4({size}.x, 0, 0, {levels})"),
                Size::WidthHeight => format!("ivec4({size}, 0, {levels})"),
                Size::WidthHeightDepth => format!("ivec4({size}, {levels})"),
                Size::WidthLayers => format!("ivec4({size}.xz, 0, {levels})"),
            };
            let value = if channels.len() == 4 {
                full
            } else {
                full + &swizzle_suffix(&channels)
            };
            return self.store(destination, &value, Kind::Int, false);
        }

        let offset = self.texel_offset(instruction, &shape, target)?;
        let call = if opcode == O::Txf {
            let parts = shape
                .fetch
                .ok_or_else(|| Error::Unsupported(format!("TXF on a {} texture", target.name())))?;
            let coordinates = self.coordinate(instruction, parts, Kind::Int, false)?;
            let lod = if shape.rectangle {
                "0".into()
            } else {
                self.source(&instruction.sources[0], Kind::Int, &[3])?
            };
            match &offset {
                Some(offset) => format!("texelFetchOffset({name}, {coordinates}, {lod}, {offset})"),
                None => format!("texelFetch({name}, {coordinates}, {lod})"),
            }
        } else {
            self.sample(instruction, &shape, &name, offset.as_deref())?
        };

        let raw = if target.is_shadow() {
            format!("vec4({call})")
        } else {
            call
        };
        let kind = match return_type {
            ReturnType::SignedInt => Kind::Int,
            ReturnType::UnsignedInt => Kind::Uint,
            _ => Kind::Float,
        };
        let swizzle = self
            .key
            .sampler_swizzle
            .get(slot as usize)
            .copied()
            .unwrap_or_default();
        let mapped: Option<Vec<u8>> = channels
            .iter()
            .map(|&channel| match swizzle.0[usize::from(channel)] {
                TextureSwizzle::Red => Some(0),
                TextureSwizzle::Green => Some(1),
                TextureSwizzle::Blue => Some(2),
                TextureSwizzle::Alpha => Some(3),
                TextureSwizzle::Zero | TextureSwizzle::One => None,
            })
            .collect();
        let value = match mapped {
            Some(picked) if picked == [0, 1, 2, 3] => raw,
            Some(picked) => raw + &swizzle_suffix(&picked),
            None => {
                self.helpers.insert(Helper::Swizzle(slot));
                let swizzled = format!("{}_swizzle{slot}({})", self.prefix, unwrap(&raw));
                if channels.len() == 4 {
                    swizzled
                } else {
                    swizzled + &swizzle_suffix(&channels)
                }
            }
        };
        self.store(destination, &value, kind, instruction.saturate)
    }

    fn sampler_slot(&self, instruction: &Instruction, operand: usize) -> Result<u32, Error> {
        let register = &instruction.sources[operand].register;
        if register.file != File::Sampler {
            return Err(Error::Invalid(
                "a texture instruction without a sampler".into(),
            ));
        }
        if register.indirect.is_some() || register.dimension.is_some() {
            return Err(Error::Unsupported(
                "indexing samplers indirectly (GLSL ES 3.00 wants constant indices)".into(),
            ));
        }
        let slot = u32::try_from(register.index)
            .ok()
            .filter(|&slot| (slot as usize) < MAX_SAMPLER_VIEWS)
            .ok_or(Error::TooLarge("sampler index"))?;
        if !self.sampler_declared.contains(&slot) {
            return Err(Error::Invalid(format!("SAMP[{slot}] is not declared")));
        }
        Ok(slot)
    }

    fn use_sampler(
        &mut self,
        slot: u32,
        target: TextureTarget,
        return_type: ReturnType,
        needs_level_count: bool,
    ) -> Result<(), Error> {
        let glsl_type = sampler_type(target, return_type)?;
        match self.samplers.get_mut(&slot) {
            Some(existing) => {
                if sampler_type(existing.target, existing.return_type)? != glsl_type {
                    return Err(Error::Unsupported(format!(
                        "sampler {slot} used as two types of texture"
                    )));
                }
                existing.needs_level_count |= needs_level_count;
            }
            None => {
                self.samplers.insert(
                    slot,
                    SamplerUse {
                        target,
                        return_type,
                        needs_level_count,
                    },
                );
            }
        }
        Ok(())
    }

    /// The constant `ivec2`/`ivec3` texel offset GLSL requires, from an immediate.
    fn texel_offset(
        &self,
        instruction: &Instruction,
        shape: &Shape,
        target: TextureTarget,
    ) -> Result<Option<String>, Error> {
        let Some(offset) = instruction.offsets.first() else {
            return Ok(None);
        };
        if instruction.offsets.len() > 1 {
            return Err(Error::Unsupported("more than one texel offset".into()));
        }
        // ES 3.00 has `textureGradOffset` for 2D array shadows but no other offset form.
        let array_shadow = shape.sampler == "2DArrayShadow" && instruction.opcode != Opcode::Txd;
        if shape.offset_width == 0 || array_shadow {
            return Err(Error::Unsupported(format!(
                "texel offsets on {}",
                target.name()
            )));
        }
        let immediate = (offset.file == File::Immediate)
            .then(|| self.program.immediates.get(offset.index as usize))
            .flatten()
            .ok_or_else(|| Error::Unsupported("a texel offset that is not an immediate".into()))?;
        // A 1D lookup's offset is its x; the filler row gets none.
        let used = match shape.gradient_channels {
            1 => 1,
            channels => channels.min(shape.offset_width),
        };
        let mut values: Vec<String> = offset.swizzle[..used]
            .iter()
            .map(|&channel| format!("{}", immediate.bits[usize::from(channel & 3)] as i32))
            .collect();
        values.resize(shape.offset_width, "0".into());
        Ok(Some(format!(
            "{}({})",
            type_name(Kind::Int, shape.offset_width),
            values.join(", ")
        )))
    }

    /// The coordinate argument: `parts` of the first source as `kind`, divided by w for `TXP`.
    fn coordinate(
        &mut self,
        instruction: &Instruction,
        parts: &[Part],
        kind: Kind,
        projective: bool,
    ) -> Result<String, Error> {
        let source = &instruction.sources[0];
        let divisor = if projective {
            Some(self.source(source, kind, &[3])?)
        } else {
            None
        };
        let divide = |value: String| match &divisor {
            Some(divisor) => format!("({value} / {divisor})"),
            None => value,
        };
        // Leading channels in order read as one swizzle, `in_0.xy`.
        let leading: Vec<u8> = parts
            .iter()
            .map_while(|part| match part {
                Part::Channel(channel) => Some(*channel),
                Part::Filler => None,
            })
            .enumerate()
            .take_while(|&(position, channel)| usize::from(channel) == position)
            .map(|(_, channel)| channel)
            .collect();
        if leading.len() == parts.len() {
            return Ok(divide(self.source(source, kind, &leading)?));
        }
        let filler = if kind == Kind::Int { "0" } else { "0.5" };
        let mut values = Vec::with_capacity(parts.len());
        for part in parts {
            values.push(match part {
                Part::Channel(channel) => {
                    unwrap(&divide(self.source(source, kind, &[*channel])?)).into()
                }
                Part::Filler => String::from(filler),
            });
        }
        Ok(format!(
            "{}({})",
            type_name(kind, parts.len()),
            values.join(", ")
        ))
    }

    /// `texture`, `textureLod`, `textureGrad` and their `Offset` forms.
    fn sample(
        &mut self,
        instruction: &Instruction,
        shape: &Shape,
        name: &str,
        offset: Option<&str>,
    ) -> Result<String, Error> {
        use Opcode as O;
        let opcode = instruction.opcode;
        let projective = opcode == O::Txp;
        let mut coordinates = if shape.rectangle {
            // Unnormalised x and y, then the rest.
            let xy = self.coordinate(instruction, XY, Kind::Float, projective)?;
            let normalised = format!("{xy} / vec2(textureSize({name}, 0))");
            if shape.coordinates.len() == 2 {
                normalised
            } else {
                let rest = self.coordinate(instruction, &[C(2)], Kind::Float, projective)?;
                format!("vec3({normalised}, {})", unwrap(&rest))
            }
        } else {
            self.coordinate(instruction, shape.coordinates, Kind::Float, projective)?
        };
        coordinates = String::from(unwrap(&coordinates));
        let source = &instruction.sources[0];
        let fragment = self.stage == Stage::Fragment;
        let no_bias = |what: &str| Error::Unsupported(format!("a {what} lookup with a bias"));
        Ok(match opcode {
            O::Tex | O::Txp => match offset {
                Some(offset) => format!("textureOffset({name}, {coordinates}, {offset})"),
                None => format!("texture({name}, {coordinates})"),
            },
            O::Txb | O::Txb2 => {
                if !fragment {
                    return Err(Error::Unsupported(
                        "a bias outside a fragment shader".into(),
                    ));
                }
                // TXB keeps the bias in w, which a shadow cube needs for its reference (that is
                // what TXB2 is for), and ES 3.00 has no biased 2D array shadow lookup at all.
                if shape.sampler == "2DArrayShadow" {
                    return Err(no_bias("2D array shadow"));
                }
                let bias = if opcode == O::Txb2 {
                    if !matches!(shape.sampler, "Cube" | "CubeShadow") {
                        return Err(Error::Unsupported("TXB2 outside a cube map".into()));
                    }
                    self.source(&instruction.sources[1], Kind::Float, &[0])?
                } else {
                    if shape.sampler == "CubeShadow" {
                        return Err(Error::Invalid("TXB on a shadow cube (that is TXB2)".into()));
                    }
                    self.source(source, Kind::Float, &[3])?
                };
                let bias = unwrap(&bias);
                match offset {
                    Some(offset) => {
                        format!("textureOffset({name}, {coordinates}, {offset}, {bias})")
                    }
                    None => format!("texture({name}, {coordinates}, {bias})"),
                }
            }
            O::Txl => {
                if matches!(shape.sampler, "2DArrayShadow" | "CubeShadow") {
                    return Err(Error::Unsupported(
                        "textureLod on array and cube shadows (GLSL ES 3.20)".into(),
                    ));
                }
                let lod = self.source(source, Kind::Float, &[3])?;
                let lod = unwrap(&lod);
                match offset {
                    Some(offset) => {
                        format!("textureLodOffset({name}, {coordinates}, {lod}, {offset})")
                    }
                    None => format!("textureLod({name}, {coordinates}, {lod})"),
                }
            }
            O::Txd => {
                let x = self.gradient(instruction, 1, shape, name)?;
                let y = self.gradient(instruction, 2, shape, name)?;
                match offset {
                    Some(offset) => {
                        format!("textureGradOffset({name}, {coordinates}, {x}, {y}, {offset})")
                    }
                    None => format!("textureGrad({name}, {coordinates}, {x}, {y})"),
                }
            }
            other => return Err(Error::Unsupported(format!("{} lookups", other.name()))),
        })
    }

    fn gradient(
        &mut self,
        instruction: &Instruction,
        operand: usize,
        shape: &Shape,
        name: &str,
    ) -> Result<String, Error> {
        const FIRST_CHANNELS: [u8; 3] = [0, 1, 2];
        let channels = &FIRST_CHANNELS[..shape.gradient_channels];
        let value = self.source(&instruction.sources[operand], Kind::Float, channels)?;
        let value = if shape.gradient_channels < shape.gradient_width {
            format!("vec2({}, 0.0)", unwrap(&value))
        } else {
            String::from(unwrap(&value))
        };
        Ok(if shape.rectangle {
            format!("{value} / vec2(textureSize({name}, 0))")
        } else {
            value
        })
    }
}
