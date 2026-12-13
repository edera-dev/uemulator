#version 300 es
precision highp float;
precision highp int;

uniform float virgl_alpha_reference;
in vec4 v_generic9;
layout(location = 0) out vec4 fsout_c0;
layout(location = 1) out vec4 fsout_c1;
vec4 in_0;
uvec4 out_0;

void main()
{
    in_0 = v_generic9;
    out_0 = floatBitsToUint(in_0);
    if (!(uintBitsToFloat(out_0.w) > virgl_alpha_reference)) discard;
    fsout_c0 = uintBitsToFloat(out_0);
    fsout_c1 = uintBitsToFloat(out_0.zyxw);
}
