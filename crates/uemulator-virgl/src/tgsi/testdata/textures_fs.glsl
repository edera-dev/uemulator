#version 300 es
precision highp float;
precision highp int;

uniform highp sampler2D fs_samp0;
uniform highp sampler2DArray fs_samp1;
uniform highp sampler2DShadow fs_samp2;
uniform highp samplerCube fs_samp3;
uniform highp usampler3D fs_samp4;
uniform int fs_samp4_levels;
uniform highp sampler2D fs_samp5;
uniform highp sampler2D fs_samp6;
uniform highp samplerCubeShadow fs_samp7;
uniform highp isampler2D fs_samp8;
in vec4 v_texcoord0;
centroid in vec4 v_texcoord1;
layout(location = 0) out vec4 fsout_c0;
layout(location = 1) out vec4 fsout_c1;
vec4 in_0;
vec4 in_1;
uvec4 temp0;
uvec4 temp1;
uvec4 temp2;
uvec4 temp3;
uvec4 temp4;
uvec4 out_0;
uvec4 out_1;

void main()
{
    in_0 = v_texcoord0;
    in_1 = v_texcoord1;
    temp0 = floatBitsToUint(textureLodOffset(fs_samp0, in_0.xy, in_0.w, ivec2(1, -2)));
    temp1 = floatBitsToUint(texture(fs_samp0, in_0.xy, in_0.w));
    temp2 = floatBitsToUint(textureGrad(fs_samp1, in_1.xyz, in_0.xy, in_0.zw));
    temp3.x = floatBitsToUint(vec4(texture(fs_samp2, in_0.xyz)).x);
    temp3.y = floatBitsToUint(texture(fs_samp3, in_1.xyz).y);
    temp4 = uvec4(ivec4(in_0));
    temp4 = texelFetch(fs_samp4, ivec3(temp4.xyz), int(temp4.w));
    temp3.zw = uvec2(ivec4(textureSize(fs_samp4, 0), fs_samp4_levels).zw);
    temp2.w = floatBitsToUint(texture(fs_samp5, vec2(in_0.x, 0.5)).w);
    temp1.z = floatBitsToUint(texture(fs_samp6, in_1.xy / vec2(textureSize(fs_samp6, 0))).z);
    temp1.w = floatBitsToUint(vec4(texture(fs_samp7, in_1)).w);
    temp4.xy = uvec2(texelFetchOffset(fs_samp8, ivec2(0), 0, ivec2(1, -2)).xy);
    temp0 = floatBitsToUint(uintBitsToFloat(temp0) + uintBitsToFloat(temp1));
    temp0 = floatBitsToUint(uintBitsToFloat(temp0) + uintBitsToFloat(temp2));
    temp0 = floatBitsToUint(uintBitsToFloat(temp0) * uintBitsToFloat(temp3));
    temp1.xy = floatBitsToUint(vec2(temp4.xy));
    out_0 = temp0;
    out_1 = temp1;
    fsout_c0 = uintBitsToFloat(out_0);
    fsout_c1 = uintBitsToFloat(out_1);
}
