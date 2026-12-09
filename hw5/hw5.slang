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
};

struct DepthOutput {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
}

uniform ShadowView shadow_view;
uniform float4x4 light_MVP;
Texture2D<float> shadow_map;
uniform float biasA;
uniform float biasB;
uniform int use_jitter;
uniform float res_factor;
uniform float min_size; 
uniform int num_samples;
uniform int min_samples;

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

// taken from Nathan Reed: https://www.reedbeta.com/blog/hash-functions-for-gpu-rendering/
uint pcg_hash(uint input) {
    uint state = input * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand_pcg(uint2 pixel, uint sample_index, uint stream) {
    uint h = pcg_hash(pixel.x);
    h = pcg_hash(h + pixel.y);
    h = pcg_hash(h + sample_index);
    h = pcg_hash(h + stream);
    return float(h >> 8) / 16777216.0; // clamps values to [0,1)
}

float compare_texel(Texture2D<float> map, int map_size, float2 position, float z, float bias) {
    if (position.x < 0 || position.x >= map_size || position.y < 0 || position.y >= map_size) return 1.0;
    float stored = map.Load(int3(int2(position), 0));
    return (z - bias > stored) ? 0.0 : 1.0;
}

float visibility(Texture2D<float> map, ShadowView sv, float3 world_pos, uint2 pixel) {

    float3 dp_dx = ddx(world_pos);
    float3 dp_dy = ddy(world_pos);

    float4 dq_dx = mul(sv.light_matrix, float4(dp_dx, 0));
    float4 dq_dy = mul(sv.light_matrix, float4(dp_dy, 0));

    float2 duv_dx = float2(0.5 * dq_dx.x, -0.5 * dq_dx.y);
    float2 duv_dy = float2(0.5 * dq_dy.x, -0.5 * dq_dy.y);

    float2 size = abs(duv_dx) + abs(duv_dy);

    float4 q = mul(sv.light_matrix, float4(world_pos, 1));
    float2 uv = float2(0.5 + 0.5 * q.x, 0.5 - 0.5 * q.y);
    float z = q.z;

    if (z < 0 || z > 1) return 1.0;

    float2 half_width = size * sv.map_size * res_factor; // texels
    half_width = float2(max(half_width.x, min_size), max(half_width.y, min_size));

    int2 n;
    float area = 4 * half_width.x * half_width.y; // texels

    if (area < num_samples) {
        // small region - one sample per texel
        n.x = int(2 * half_width.x + 0.5);
        n.y = int(2 * half_width.y + 0.5);
        n.x = min(max(min_samples, n.x), num_samples);
        n.y = min(max(min_samples, n.y), num_samples);
    } else {
        // larger region - split samples to match shape
        n.y = int(sqrt(half_width.y * num_samples / half_width.x) + 0.5);
        n.y = min(max(min_samples, n.y), num_samples);
        n.x = int(float(num_samples) / n.y + 0.5);
        n.x = min(max(min_samples, n.x), num_samples);
    }

    float2 center = uv * sv.map_size;
    float2 cell = 2 * half_width / float2(n);

    float lit = 0;
    for (int i = 0; i < n.x; i++) {
        for (int j = 0; j < n.y; j++) {
            int k = i * n.y + j;
            float2 jitter = bool(use_jitter) ? float2(rand_pcg(pixel, k, 0), rand_pcg(pixel, k, 1)) : float2(0.5);
            float2 offset = -1 * half_width + (float2(i, j) + jitter) * cell;
            float bias = lerp(biasA, biasB, rand_pcg(pixel, k, 2)) / sv.depth_range;
            lit += compare_texel(map, sv.map_size, center + offset, z, bias);
        }
    }
    return lit / (n.x * n.y);
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {
    // HW 2.7 TODO: implement

    float3 n = normalize(input.world_normal);
    float3 l = normalize(light_dir);
    float3 v = normalize(camera_position - input.world_position);
    float3 Kd = Kd_texture.Sample(Kd_sampler, input.uv).rgb;

    float4 texel = Kd_texture.Sample(Kd_sampler, input.uv);
    if (texel.w < 0.5) discard;


    float vis = visibility(shadow_map, shadow_view, input.world_position, uint2(input.position.xy));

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
DepthOutput depth_vertex_main(uint vid : SV_VertexID) {
    float4 p = mul(light_MVP, float4(vertices[vid],1.0));
    return DepthOutput(p,vertex_uvs[vid]);
}

[shader("fragment")]
void depth_fragment_main(DepthOutput input) {
    if ((Kd_texture.Sample(Kd_sampler, input.uv)).w < 0.5) discard;
}