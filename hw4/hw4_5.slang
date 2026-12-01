struct CorrectionContext {
    StructuredBuffer<float> inv_masses;
    StructuredBuffer<float3> positions_in;
}

void predict(uint tid : SV_DispatchThreadID,
             // Updated position
             RWStructuredBuffer<float3> positions,
             // Store the position before update
             RWStructuredBuffer<float3> old_positions,
             RWStructuredBuffer<float3> velocities,
             StructuredBuffer<float> inv_masses,
             uniform uint num_particles,
             // time step size
             uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.2. Your code below.
    float3 x = positions[tid];
    float3 v = velocities[tid];

    old_positions[tid] = x;
    if (inv_masses[tid] == 0) {
        return;
    }

    float3 vp = v + dt * float3(0, -9.8, 0);
    float3 xp = x + dt * vp;
    
    positions[tid] = xp;
    velocities[tid] = vp;

}

float3 calculate_correction(int i, int j, float rest_length, CorrectionContext c) {
    float3 xi = c.positions_in[i];
    float3 xj = c.positions_in[j];
    
    float wi = c.inv_masses[i];
    float wj = c.inv_masses[j];
    
    float3 correction = 0;
    float3 delta = xj - xi;
    float len = length(delta);
    float w = wi + wj;

    if (w > 0 && len > 1e-8) {
        correction = (wi / w) * (len - rest_length) * (delta / len);
    }
    return correction;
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
                      // Plane stores (a, b, c, d) where ax+by+cz=d
                      // a, b, c are normalized to a unit 3D vector
                      StructuredBuffer<float4> planes,
                      // Sphere stores center (xyz) + radius (w)
                      StructuredBuffer<float4> spheres,
                      // Contact plane: dot(n, x) = d, with unit normal n
                      // Set to (0, 0, 0, 0) if there is no contact
                      RWStructuredBuffer<float4> contact_planes,
                      uniform uint num_particles,
                      uniform uint num_planes,
                      uniform uint num_spheres,
                      // How much should we shift the generated 
                      // contact plane in the normal direction
                      // (similar to how we shifted the floor by 0.03
                      //  earlier)
                      uniform float collision_distance,
                      // When the signed distance function
                      // evaluates to a value below 
                      // contact_margin + collision_distance
                      // (even when it's positive), we count the
                      // particle to be inside the collider and
                      // a collision event has happened.
                      uniform float contact_margin) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.5. Your code below.

    float3 x = positions[tid];
    bool init_contact_plane = false;
    sdf_res best_res;
    contact_planes[tid] = float4(0);                                 // [C]

    for (int i = 0; i < num_spheres; i++) {
        sdf_res res = sphere_sdf(x, spheres[i].xyz, spheres[i].w);
        if (res.d < contact_margin + collision_distance              // [D]
            && (!init_contact_plane || res.d < best_res.d)) {        // [E]
            best_res = res;
            init_contact_plane = true;
            contact_planes[tid] = float4(res.n,                      // [F]
                dot(res.n, spheres[i].xyz + res.n * spheres[i].w) + collision_distance);
        }
    }

    for (int i = 0; i < num_planes; i++) {
        sdf_res res = plane_sdf(x, planes[i]);
        if (res.d < contact_margin + collision_distance
            && (!init_contact_plane || res.d < best_res.d)) {
            best_res = res;
            init_contact_plane = true;
            contact_planes[tid] = float4(res.n, planes[i].w + collision_distance);  // [G]
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         StructuredBuffer<float3> old_positions,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         StructuredBuffer<uint> row_ptr,
                         StructuredBuffer<uint> neighbors,
                         StructuredBuffer<float> neighbor_rest,
                         // Contact plane: dot(n, x) = d, with unit normal n
                         StructuredBuffer<float4> contact_planes,
                         uniform uint num_particles,
                         uniform float static_friction,
                         uniform float kinetic_friction) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.5. Your code below.
    float3 correction = 0;
    int count = 0;
    CorrectionContext c = CorrectionContext(inv_masses, positions_in);

    int start = row_ptr[tid];                                        // [A]
    int end = row_ptr[tid + 1];

    for (int i = start; i < end; i++) {
        correction += calculate_correction(tid, neighbors[i], neighbor_rest[i], c);
        count += 1;
    }

    if (count > 0) correction /= count;

    float3 x = positions_in[tid] + correction;                       // [B]

    // new: contact
    float4 plane = contact_planes[tid];
    float3 n = plane.xyz;

    if (inv_masses[tid] > 0 && (n.x != 0 || n.y != 0 || n.z != 0)) { // [C]
        float penetration = max(0.0,plane.w - dot(n,x));             // [D]
        x += n * penetration;                                        // [E]

        float3 d_x = x - old_positions[tid];                         // [F]
        float3 tang = d_x - dot(d_x, n) * n;                         // [G]
        float tang_len = length(tang);

        if (penetration > 0 && tang_len > 1e-8) {                    // [H]
            if (tang_len <= static_friction * penetration) {         // [I]
                x -= tang;
            } else {                                                 // [J]
                x -= (tang / tang_len) * min(kinetic_friction * penetration, tang_len);
            }
        }
    }
    positions_out[tid] = x;
    }


[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid : SV_DispatchThreadID,
                     RWStructuredBuffer<float3> positions,
                     StructuredBuffer<float3> old_positions,
                     RWStructuredBuffer<float3> velocities,
                     StructuredBuffer<float> inv_masses,
                     uniform uint num_particles,
                     uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.5. Your code below.
    if (inv_masses[tid] == 0) return;

    velocities[tid] = (positions[tid] - old_positions[tid]) / dt;
}
