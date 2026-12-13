#version 300 es
precision highp float;
precision highp int;

uniform bool virgl_flip_y;
uniform uvec4 vs_const[2];
layout(std140) uniform vs_ubo1 { uvec4 vs_ubo1_data[16]; };
layout(location = 0) in vec4 in_0;
layout(location = 1) in ivec4 in_1;
flat out vec4 v_bcolor0;
flat out vec4 v_color0;
flat out vec4 v_generic0;
centroid out vec4 v_generic1;
ivec4 sv_0;
ivec4 sv_1;
ivec4 addr0;
uvec4 temp0;
uvec4 temp1;
uvec4 temp2;
uvec4 out_0;
uvec4 out_1;
uvec4 out_2;
uvec4 out_3;
uvec4 out_4;
uvec4 out_5;
uvec4 out_6;

void main()
{
    sv_0 = ivec4(gl_InstanceID, 0, 0, 0);
    sv_1 = ivec4(gl_VertexID, 0, 0, 0);
    temp0.x = uint(sv_0.x) * 2u;
    temp0.x = temp0.x + uint(sv_1.x);
    temp0.y = temp0.x & 31u;
    temp0.z = uint(in_1.x) << (2u & 31u);
    temp0.w = uint(in_1.y >> (31u & 31u));
    temp1.x = ~temp0.x;
    temp1.y = uint(-int(temp0.x));
    temp1.z = uint(max(int(temp0.y), -int(temp0.z)));
    temp1.w = min(temp0.w, 16u);
    temp2 = floatBitsToUint(vec4(temp1));
    addr0.x = int(temp0.y);
    temp2.xy = vs_ubo1_data[clamp(addr0.x + 2, 0, 15)].zw;
    temp1.x = uint(temp0.x != 4294967295u) * 0xffffffffu;
    temp1.y = temp1.x ^ 4294967295u;
    temp1.z = temp1.x * temp1.y + 16u;
    temp1.w = uint(sign(int(temp0.z)));
    out_1 = temp1;
    out_2 = temp2;
    out_0 = floatBitsToUint(in_0.zyxw * uintBitsToFloat(vs_const[0]) + uintBitsToFloat(vs_const[1]));
    out_3.x = 1065353216u;
    out_4 = uvec4(1065353216u, 0u, 0u, 1065353216u);
    out_5 = uvec4(0u, 1065353216u, 0u, 1065353216u);
    out_6 = uvec4(2139095040u, 1u, 0u, 0u);
    gl_Position = uintBitsToFloat(out_0);
    if (virgl_flip_y) gl_Position.y = -gl_Position.y;
    v_generic0 = uintBitsToFloat(out_1);
    v_generic1 = uintBitsToFloat(out_2);
    gl_PointSize = uintBitsToFloat(out_3.x);
    v_color0 = uintBitsToFloat(out_4);
    v_bcolor0 = uintBitsToFloat(out_5);
}
