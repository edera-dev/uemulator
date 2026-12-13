#version 300 es
precision highp float;
precision highp int;

uniform uvec4 fs_const[2];
uniform highp sampler2D fs_samp0;
uniform highp sampler2D fs_samp1;
flat in vec4 v_bcolor0;
flat in vec4 v_color0;
in vec4 v_texcoord0;
layout(location = 0) out vec4 fsout_c0;
vec4 in_0;
vec4 in_1;
uvec4 temp0;
uvec4 temp1;
uvec4 temp2;
uvec4 out_0;

vec4 fs_swizzle1(vec4 color)
{
    return vec4(color.z, color.y, color.x, 1.0);
}

void main()
{
    in_0 = v_texcoord0;
    in_1 = gl_FrontFacing ? v_color0 : v_bcolor0;
    temp0 = floatBitsToUint(texture(fs_samp0, in_0.xy).zyxw);
    temp1 = floatBitsToUint(fs_swizzle1(texture(fs_samp1, in_0.xy / in_0.w)));
    temp2.x = floatBitsToUint(float(uintBitsToFloat(temp0.w) < 0.5));
    if (any(lessThan(-uintBitsToFloat(temp2.xxxx), vec4(0.0)))) discard;
    temp0.xyz = floatBitsToUint(mix(uintBitsToFloat(temp0.xyz), uintBitsToFloat(temp1.xyz), uintBitsToFloat(fs_const[0].www)));
    temp0 = floatBitsToUint(clamp(uintBitsToFloat(temp0) * in_1, 0.0, 1.0));
    temp0.w = floatBitsToUint(abs(uintBitsToFloat(fs_const[1].x)) + (-1.0));
    out_0 = temp0;
    fsout_c0 = uintBitsToFloat(out_0);
}
