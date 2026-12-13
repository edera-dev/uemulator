use super::*;
use crate::formats::{
    R8G8B8A8_SNORM, R11G11B10_FLOAT, R32G32B32_FLOAT, R32G32B32A32_FLOAT, RGTC1_UNORM,
    Z24_UNORM_S8_UINT,
};

fn word(caps: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(caps[at..at + 4].try_into().unwrap())
}

fn has_format(caps: &[u8], mask: usize, format: u32) -> bool {
    // Mesa's `virgl_format_check_bitmask`: word format / 32, bit format % 32.
    word(caps, mask + format as usize / 32 * 4) & (1 << (format % 32)) != 0
}

#[test]
fn the_capsets_are_the_size_of_the_structs_and_carry_their_version() {
    let limits = HostLimits::default();
    let v1 = capset_v1(&limits);
    let v2 = capset_v2(&limits, "WebGL2");
    assert_eq!(v1.len(), VIRGL_BYTES);
    assert_eq!(v2.len(), VIRGL2_BYTES);
    assert_eq!(word(&v1, MAX_VERSION), 1);
    assert_eq!(word(&v2, MAX_VERSION), 2);
    // The v2 struct starts with the v1 struct; only the version differs.
    assert_eq!(v1[4..], v2[4..VIRGL_BYTES]);
}

#[test]
fn the_fields_mesa_needs_are_where_virgl_hw_h_puts_them() {
    let limits = HostLimits {
        max_texture_size: 16384,
        max_draw_buffers: 8,
        max_vertex_attribs: 16,
        max_vertex_output_components: 120,
        ..HostLimits::default()
    };
    let caps = capset_v2(&limits, "WebGL2");
    assert_eq!(word(&caps, 264), 130, "glsl_level");
    assert_eq!(word(&caps, 280), 8, "max_render_targets");
    assert_eq!(word(&caps, 352), 30, "max_vertex_outputs");
    assert_eq!(word(&caps, 356), 16, "max_vertex_attribs");
    assert_eq!(
        word(&caps, 392),
        1 << 19,
        "capability_bits: HOST_IS_GLES only"
    );
    assert_eq!(word(&caps, 484), 16384, "max_texture_2d_size");
    assert_eq!(
        f32::from_bits(word(&caps, 312)),
        255.0,
        "max_aliased_point_size"
    );
    assert_eq!(word(&caps, 364) as i32, -8, "min_texel_offset");
    assert_eq!(word(&caps, 368), 7, "max_texel_offset");
    // primitive_restart is the seventh bit of virgl_caps_bool_set1, ubo the nineteenth.
    let bool_set = word(&caps, 260);
    assert_ne!(bool_set & (1 << 6), 0);
    assert_ne!(bool_set & (1 << 18), 0);
}

#[test]
fn the_scanout_formats_can_be_rendered_and_sampled() {
    let caps = capset_v2(&HostLimits::default(), "");
    // What a GBM surface for XRGB8888 and ARGB8888 is created with.
    for format in [B8G8R8X8_UNORM, B8G8R8A8_UNORM] {
        assert!(has_format(&caps, SCANOUT_FORMATS, format));
        assert!(has_format(&caps, RENDER_FORMATS, format));
        assert!(has_format(&caps, SAMPLER_FORMATS, format));
    }
    assert!(has_format(&caps, DEPTH_STENCIL_FORMATS, Z24_UNORM_S8_UINT));
    assert!(!has_format(&caps, RENDER_FORMATS, Z24_UNORM_S8_UINT));
    assert!(has_format(&caps, VERTEX_BUFFER_FORMATS, R32G32B32_FLOAT));
    assert!(has_format(&caps, SAMPLER_FORMATS, R8G8B8X8_UNORM));
}

#[test]
fn the_renderer_name_is_cut_to_leave_its_terminator() {
    let long = "x".repeat(100);
    let caps = capset_v2(&HostLimits::default(), &long);
    let name = &caps[RENDERER_NAME..RENDERER_NAME + RENDERER_NAME_BYTES];
    assert_eq!(name.iter().filter(|&&byte| byte == b'x').count(), 63);
    assert_eq!(name[63], 0);
    assert_eq!(word(&caps, MAX_TEXTURE_SAMPLERS), 16);
}

#[test]
fn render_formats_follow_the_host_features() {
    let plain = capset_v2(&HostLimits::default(), "");
    let features = HostFeatures {
        color_buffer_float: true,
        draw_buffers_indexed: true,
        timer_query: true,
        float_linear: true,
    };
    let float = capset_v2_with(&HostLimits::default(), "", &features);
    for format in [R32G32B32A32_FLOAT, R11G11B10_FLOAT] {
        assert!(has_format(&plain, SAMPLER_FORMATS, format));
        assert!(!has_format(&plain, RENDER_FORMATS, format));
        assert!(has_format(&float, RENDER_FORMATS, format));
    }
    // Emulated (decompressed) and sample-only formats.
    assert!(has_format(&plain, SAMPLER_FORMATS, RGTC1_UNORM));
    assert!(has_format(&plain, SAMPLER_FORMATS, R8G8B8A8_SNORM));
    assert!(!has_format(&plain, RENDER_FORMATS, R8G8B8A8_SNORM));
    // Independent blending, timer queries, occlusion queries and conditional rendering.
    assert_eq!(word(&plain, BOOL_SET1) & 0b11, 0);
    assert_eq!(word(&float, BOOL_SET1) & 0b11, 0b11);
    assert_ne!(word(&float, BOOL_SET1) & (1 << 12), 0);
    assert_ne!(word(&plain, BOOL_SET1) & (1 << 11), 0);
    assert_ne!(word(&plain, BOOL_SET1) & (1 << 4), 0);
    // Fake multisampling.
    assert_eq!(word(&plain, MAX_SAMPLES), 1);
}

#[test]
fn host_features_survive_their_bits() {
    let fields = [
        HostFeatures {
            color_buffer_float: true,
            ..HostFeatures::default()
        },
        HostFeatures {
            draw_buffers_indexed: true,
            ..HostFeatures::default()
        },
        HostFeatures {
            timer_query: true,
            ..HostFeatures::default()
        },
        HostFeatures {
            float_linear: true,
            ..HostFeatures::default()
        },
    ];
    let mut seen = 0;
    for features in fields {
        let bits = features.to_bits();
        assert_eq!(bits.count_ones(), 1, "{features:?}");
        assert_eq!(seen & bits, 0, "two fields share a bit");
        seen |= bits;
        assert_eq!(HostFeatures::from_bits(bits), features);
    }
    assert_eq!(HostFeatures::from_bits(0), HostFeatures::default());
    // A bit a newer page sets is ignored, not misread.
    assert_eq!(HostFeatures::from_bits(1 << 31), HostFeatures::default());
}
