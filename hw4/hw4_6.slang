struct BVHNode {
    float3 bbox_min;
    float3 bbox_max;

    // which BVH node we should skip
    // to if this node is totally not
    // intersecting the ray
    // if next_index < 0, then we don't
    // have the next node to skip to
    int next_index;

    uint triangle_begin;
    uint triangle_end;

    bool is_leaf;
};

float point_aabb_distance(float3 x, float3 bmin, float3 bmax) {
    return length(x - clamp(x, bmin, bmax));
}

struct ClosestPoint {
    float3 position;
    float3 bary;
};

// From https://iquilezles.org/articles/distfunctions/
ClosestPoint closest_point_triangle(
        float3 p, float3 a, float3 b, float3 c) {
    float3 ba = b - a, pa = p - a;
    float3 cb = c - b, pb = p - b;
    float3 ac = a - c, pc = p - c;
    float3 nor = cross(ba, ac);

    float t0 = clamp(dot(ba, pa) / dot(ba, ba), 0.0, 1.0);
    float t1 = clamp(dot(cb, pb) / dot(cb, cb), 0.0, 1.0);
    float t2 = clamp(dot(ac, pc) / dot(ac, ac), 0.0, 1.0);

    float3 q0 = a + ba * t0;
    float3 q1 = b + cb * t1;
    float3 q2 = c + ac * t2;

    if (sign(dot(cross(ba, nor), pa)) +
        sign(dot(cross(cb, nor), pb)) +
        sign(dot(cross(ac, nor), pc)) < 2.0) {

        float d0 = dot(p - q0, p - q0);
        float d1 = dot(p - q1, p - q1);
        float d2 = dot(p - q2, p - q2);

        if (d0 < d1 && d0 < d2)
            return {q0, float3(1.0 - t0, t0, 0.0)};
        if (d1 < d2)
            return {q1, float3(0.0, 1.0 - t1, t1)};
        return {q2, float3(t2, 0.0, 1.0 - t2)};
    }

    float inv_nor2 = 1.0 / dot(nor, nor);
    float3 q = p - nor * (dot(nor, pa) * inv_nor2);

    float wb = dot(cross(pa, ac), nor) * inv_nor2;
    float wc = dot(cross(pa, ba), nor) * inv_nor2;
    return {q, float3(1.0 - wb - wc, wb, wc)};
}

struct sdf_res {
    float3 n;
    float d;
}

sdf_res sphere_sdf(float3 p, float3 c, float r) {
    float d = length(p - c) - r;
    float len = length(p-c);
    float3 n = len > 1e-8 ? (p - c) / len : float3(0,1,0);
    return sdf_res(n, d);
}

sdf_res plane_sdf(float3 p, float4 plane) {
    float3 n = plane.xyz;
    float d = dot(n, p) - plane.w;
    return sdf_res(n, d);
}


[shader("compute")]
[numthreads(64, 1, 1)]
void detect_collision(uint tid : SV_DispatchThreadID,
                      StructuredBuffer<float3> positions,
                      StructuredBuffer<float> inv_masses,
                      StructuredBuffer<float4> planes,
                      StructuredBuffer<float4> spheres,
                      StructuredBuffer<float3> mesh_vertices,
                      StructuredBuffer<float3> mesh_vertex_normals,
                      StructuredBuffer<uint3> mesh_triangles,
                      StructuredBuffer<BVHNode> bvh_nodes,
                      RWStructuredBuffer<float4> contact_planes,
                      uniform uint num_particles,
                      uniform uint num_planes,
                      uniform uint num_spheres,
                      uniform uint num_bvh_nodes,
                      uniform float collision_distance,
                      uniform float contact_margin) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.6. Your code below.

    float3 x = positions[tid];
    bool init_contact_plane = false;
    sdf_res best_res;
    contact_planes[tid] = float4(0);

    for (int i = 0; i < num_spheres; i++) {
        sdf_res res = sphere_sdf(x, spheres[i].xyz, spheres[i].w);
        if (res.d < contact_margin + collision_distance && (!init_contact_plane || res.d < best_res.d)) {
            best_res = res;
            init_contact_plane = true;
            contact_planes[tid] = float4(res.n, dot(res.n, spheres[i].xyz + res.n * spheres[i].w) + collision_distance);
        }
    }

    for (int i = 0; i < num_planes; i++) {
        sdf_res res = plane_sdf(x, planes[i]);
        if (res.d < contact_margin + collision_distance && (!init_contact_plane || res.d < best_res.d)) {
            best_res = res;
            init_contact_plane = true;
            contact_planes[tid] = float4(res.n, planes[i].w + collision_distance);
        }
    }

    float best_tri_d = contact_margin + collision_distance;
    int best_tri = -1;
    ClosestPoint best_close_point;

    int nodeInd = 0;
    while (nodeInd >= 0 && nodeInd < (int)num_bvh_nodes) {
        BVHNode node = bvh_nodes[nodeInd];

        float boxDist = point_aabb_distance(x, node.bbox_min, node.bbox_max);
        if (boxDist >= best_tri_d) {
            nodeInd = node.next_index;
            continue;
        }

        if (node.is_leaf) {
            for (uint t = node.triangle_begin; t < node.triangle_end; t++) {
                uint3 tri = mesh_triangles[t];
                float3 p0 = mesh_vertices[tri.x];
                float3 p1 = mesh_vertices[tri.y];
                float3 p2 = mesh_vertices[tri.z];
                ClosestPoint closePoint = closest_point_triangle(x, p0, p1, p2);

                float3 p = closePoint.position;
                float d = length(x - p);
                if (d < best_tri_d) {
                    best_tri_d = d;
                    best_tri = t;
                    best_close_point = closePoint;
                }
            }
            nodeInd = node.next_index;
        } else {
            nodeInd += 1;
        }

    }

    if (best_tri >= 0) {
        uint3 tri = mesh_triangles[best_tri];
        float3 p0 = mesh_vertices[tri.x];
        float3 p1 = mesh_vertices[tri.y];
        float3 p2 = mesh_vertices[tri.z];

        float3 face_normal = normalize(cross(p1 - p0, p2 - p0));
        float3 phong_normal = normalize(best_close_point.bary.x * mesh_vertex_normals[tri.x] + best_close_point.bary.y * mesh_vertex_normals[tri.y] + best_close_point.bary.z * mesh_vertex_normals[tri.z]);
        if (dot(face_normal, phong_normal) < 0) face_normal = -1 * face_normal;

        float w = dot(face_normal, best_close_point.position);
        float distSigned = dot(face_normal, x) - w;

        if (!init_contact_plane || distSigned < best_res.d) {
            best_res = sdf_res(face_normal, distSigned);
            init_contact_plane = true;
            contact_planes[tid] = float4(face_normal, w + collision_distance);
        }
    }
}
