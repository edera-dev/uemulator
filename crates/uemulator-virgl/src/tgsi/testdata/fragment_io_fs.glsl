#version 300 es
precision highp float;
precision highp int;

uniform float virgl_framebuffer_height;
in vec4 v_bcolor0;
in vec4 v_color0;
in vec4 v_color1;
in vec4 v_fog0;
layout(location = 0) out vec4 fsout_c0;
layout(location = 1) out uvec4 fsout_c1;
vec4 in_0;
vec4 in_1;
vec4 in_2;
vec4 in_3;
vec4 in_4;
vec4 in_5;
vec4 in_6;
vec4 in_7;
uvec4 temp0;
uvec4 out_0;
uvec4 out_1;
uvec4 out_2;

void main()
{
    in_0 = vec4(gl_FragCoord.x - 0.5, virgl_framebuffer_height - gl_FragCoord.y - 0.5, gl_FragCoord.z, gl_FragCoord.w);
    in_1 = vec4(gl_FrontFacing ? 1.0 : -1.0, 0.0, 0.0, 1.0);
    in_2 = gl_FrontFacing ? v_color0 : v_bcolor0;
    in_3 = v_color1;
    in_4 = vec4(0.0, 0.0, 0.0, 1.0);
    in_5 = vec4(gl_PointCoord.x, 1.0 - gl_PointCoord.y, 0.0, 1.0);
    in_6 = vec4(gl_PointCoord.x, 1.0 - gl_PointCoord.y, 0.0, 1.0);
    in_7 = v_fog0;
    temp0 = floatBitsToUint(in_0 + in_1.xxxx);
    temp0 = floatBitsToUint(uintBitsToFloat(temp0) + in_2);
    temp0 = floatBitsToUint(uintBitsToFloat(temp0) + in_3);
    temp0 = floatBitsToUint(uintBitsToFloat(temp0) + in_4);
    temp0 = floatBitsToUint(uintBitsToFloat(temp0) + in_5);
    temp0 = floatBitsToUint(uintBitsToFloat(temp0) + in_6);
    temp0.x = floatBitsToUint(uintBitsToFloat(temp0.x) + in_7.x);
    out_0 = temp0;
    out_1.z = floatBitsToUint(in_0.z);
    out_2 = uvec4(uintBitsToFloat(temp0));
    fsout_c0 = uintBitsToFloat(out_0);
    gl_FragDepth = uintBitsToFloat(out_1.z);
    fsout_c1 = out_2;
}
