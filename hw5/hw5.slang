StructuredBuffer<float3> vertices;
StructuredBuffer<float3> vertex_normals;
StructuredBuffer<float2> vertex_uvs;
uniform float4x4 MVP;
uniform float4x4 model_matrix;
uniform float3x3 normal_matrix; // inverse transpose of the top-left 3x3 above
uniform float3 light_dir;
uniform float3 light_color;
uniform float3 camera_position;
uniform float3 Ks;
uniform float exponent;
Texture2D<float4> Kd_texture;
SamplerState Kd_sampler;

struct VertexOutput {
    float4 position : SV_Position;
    float3 world_position : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float2 uv : TEXCOORD2;
};

struct ShadowView {
    float4x4 light_matrix;
    uint map_size;
    float depth_range;
    float2 texel_size;
}

uniform ShadowView shadow_view;
uniform float4x4 light_MVP;
Texture2D<float> shadow_map;
uniform float bias_world;

[shader("vertex")]
VertexOutput vertex_main(uint vid : SV_VertexID) {
    VertexOutput output;
    // HW 2.7 TODO: implement

    float4 p = mul(MVP, float4(vertices[vid],1.0));
    output.position = p;

    output.world_position = mul(model_matrix, float4(vertices[vid],1.0)).xyz;

    output.world_normal = mul(normal_matrix, vertex_normals[vid]);

    output.uv = vertex_uvs[vid];

    return output;
}

float visibility(Texture2D<float> map, ShadowView sv, float3 world_pos) {

    float4 q = mul(sv.light_matrix, float4(world_pos, 1));
    float2 uv = float2(0.5 + 0.5 * q.x, 0.5 - 0.5 * q.y);
    float z = q.z;

    if (uv.x < 0 || uv.x > 1 || uv.y < 0 || uv.y > 1 || z < 0 || z > 1) return 1.0;

    int2 texel = int2(uv * sv.map_size);
    texel = min(texel, sv.map_size - 1);

    float stored = map.Load(int3(texel, 0));
    float bias = bias_world / sv.depth_range;
    return (z - bias > stored) ? 0.0 : 1.0;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {
    // HW 2.7 TODO: implement

    float3 n = normalize(input.world_normal);
    float3 l = normalize(light_dir);
    float3 v = normalize(camera_position - input.world_position);
    float3 Kd = Kd_texture.Sample(Kd_sampler, input.uv).rgb;

    float vis = visibility(shadow_map, shadow_view, input.world_position);

    float n_l = dot(n,l);
    float3 amb = 0.2 * Kd;
    float3 d = Kd * light_color * max(0,n_l);

    float3 spec = float3(0);
    if(n_l > 0) {
        float3 r = reflect(-1 * l, n);
        spec = Ks * light_color * pow(max(0, dot(r,v)),exponent);
    }
    float4 color = float4(amb + vis * (d + spec), 1);

    return color;
}

[shader("vertex")]
float4 depth_vertex_main(uint vid : SV_VertexID) : SV_Position {
    float4 p = mul(light_MVP, float4(vertices[vid],1.0));
    return p;
}