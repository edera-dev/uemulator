#version 300 es
precision highp float;
precision highp int;

uniform uvec4 fs_const[4];
flat in vec4 v_generic0;
layout(location = 0) out vec4 fsout_c0;
vec4 in_0;
ivec4 addr0;
uvec4 temp0;
uvec4 temp1;
uvec4 temp2;
uvec4 temp_array1[4];
uvec4 out_0;

uvec2 virgl_select(bvec2 condition, uvec2 a, uvec2 b)
{
    return uvec2(condition.x ? a.x : b.x, condition.y ? a.y : b.y);
}

void main()
{
    in_0 = v_generic0;
    temp0.x = 0u;
    temp1 = uvec4(0u);
    while (true) {
        temp2.x = uint(temp0.x >= 4u) * 0xffffffffu;
        if (temp2.x != 0u) {
            break;
        }
        addr0.x = int(temp0.x);
        temp_array1[clamp(addr0.x, 0, 3)] = fs_const[clamp(addr0.x, 0, 3)];
        temp1 = floatBitsToUint(uintBitsToFloat(temp1) + uintBitsToFloat(temp_array1[clamp(addr0.x, 0, 3)]));
        temp0.x = temp0.x + 1u;
    }
    temp2.x = uint(int(in_0.x));
    switch (int(temp2.x)) {
        case (-1):
            temp1.x = 1065353216u;
            break;
        case 2:
        case 3:
            temp1.y = 1056964608u;
            break;
        default:
            break;
    }
    temp2.xy = uvec2(lessThan(uintBitsToFloat(temp1.xy), vec2(0.5))) * 0xffffffffu;
    temp1.xy = virgl_select(notEqual(temp2.xy, uvec2(0u)), uvec2(1065353216u), temp1.xy);
    if (uintBitsToFloat(temp1.w) != 0.0) {
        temp1.z = 1073741824u;
    } else {
        temp1.z = floatBitsToUint(float(-1));
    }
    out_0 = temp1;
    fsout_c0 = uintBitsToFloat(out_0);
}
