#version 300 es
precision highp float;
precision highp int;

uniform bool virgl_flip_y;
uniform uvec4 vs_const[11];
layout(location = 0) in vec4 in_0;
layout(location = 1) in vec4 in_1;
layout(location = 2) in vec4 in_2;
out vec4 v_generic9;
uvec4 temp0;
uvec4 temp1;
uvec4 temp2;
uvec4 temp3;
uvec4 out_0;
uvec4 out_1;

void main()
{
    temp0 = floatBitsToUint(uintBitsToFloat(vs_const[4]) * in_0.xxxx);
    temp0 = floatBitsToUint(uintBitsToFloat(vs_const[5]) * in_0.yyyy + uintBitsToFloat(temp0));
    temp0 = floatBitsToUint(uintBitsToFloat(vs_const[6]) * in_0.zzzz + uintBitsToFloat(temp0));
    out_0 = floatBitsToUint(uintBitsToFloat(vs_const[7]) * in_0.wwww + uintBitsToFloat(temp0));
    temp1.xyz = floatBitsToUint(uintBitsToFloat(vs_const[8].xyz) * in_1.xxx);
    temp1.xyz = floatBitsToUint(uintBitsToFloat(vs_const[9].xyz) * in_1.yyy + uintBitsToFloat(temp1.xyz));
    temp1.xyz = floatBitsToUint(uintBitsToFloat(vs_const[10].xyz) * in_1.zzz + uintBitsToFloat(temp1.xyz));
    temp2 = floatBitsToUint(uintBitsToFloat(vs_const[0]) * in_0.xxxx);
    temp2 = floatBitsToUint(uintBitsToFloat(vs_const[1]) * in_0.yyyy + uintBitsToFloat(temp2));
    temp2 = floatBitsToUint(uintBitsToFloat(vs_const[2]) * in_0.zzzz + uintBitsToFloat(temp2));
    temp2 = floatBitsToUint(uintBitsToFloat(vs_const[3]) * in_0.wwww + uintBitsToFloat(temp2));
    temp3.x = floatBitsToUint(1.0 / uintBitsToFloat(temp2.w));
    temp2.xyz = floatBitsToUint((-uintBitsToFloat(temp2.xyz)) * uintBitsToFloat(temp3.xxx) + vec3(2.0, 2.0, 20.0));
    temp3.x = floatBitsToUint(dot(uintBitsToFloat(temp2.xyz), uintBitsToFloat(temp2.xyz)));
    temp3.x = floatBitsToUint(inversesqrt(uintBitsToFloat(temp3.x)));
    temp2.xyz = floatBitsToUint(uintBitsToFloat(temp2.xyz) * uintBitsToFloat(temp3.xxx));
    temp1.x = floatBitsToUint(dot(uintBitsToFloat(temp1.xyz), uintBitsToFloat(temp2.xyz)));
    temp1.x = floatBitsToUint(max(0.0, uintBitsToFloat(temp1.x)));
    temp1.xyz = floatBitsToUint(uintBitsToFloat(temp1.xxx) * in_2.xyz);
    temp1.w = 1065353216u;
    out_1 = temp1;
    gl_Position = uintBitsToFloat(out_0);
    if (virgl_flip_y) gl_Position.y = -gl_Position.y;
    v_generic9 = uintBitsToFloat(out_1);
}
