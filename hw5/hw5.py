import slangpy as spy
import device
import buffer
import window
import math
from . import hw2_scene
import time
import statistics
import numpy as np
import image
from PIL import Image
import os

def interpolate_transformation(transform_keyframes, t):
    # HW 2.4: implement this
    # Find the two keyframes surrounding t and linearly
    # interpolate the corresponding transformation parameters.
    #
    # Return a list of transformations in the same format
    # as the "transform" field in the scene JSON.
    interp_transforms = []

    i = 0
    max_time = transform_keyframes[-1]["time"]
    t_in = t%max_time
    while i < len(transform_keyframes):
        if t_in >= transform_keyframes[i]["time"] and t_in <= transform_keyframes[i+1]["time"]:
            break
        i += 1

    kf_0 = transform_keyframes[i]["transform"]
    kf_1 = transform_keyframes[i+1]["transform"]
    t_0 = transform_keyframes[i]["time"]
    t_1 = transform_keyframes[i+1]["time"]
    w = (t_in - t_0) / (t_1 - t_0)

    x_0 = []
    x_1 = []
    for i in range(len(kf_0)):
        (n0,v0), = kf_0[i].items()
        x_0.append([n0,v0])
        (n1,v1), = kf_1[i].items()
        x_1.append([n1,v1])

    x_t = []

    for i in range(len(x_0)):

        if x_0[i][0] == 'lookat':
            x_t.append(
                {
                    x_0[i][0]: {
                        "position": np.array(x_0[i][1]["position"])*(1-w) + np.array(x_1[i][1]["position"])*w,
                        "target": np.array(x_0[i][1]["target"])*(1-w) + np.array(x_1[i][1]["target"])*w,
                        "up": np.array(x_0[i][1]["up"])*(1-w) + np.array(x_1[i][1]["up"])*w
                    }
                }
            )
        else:
            x_t.append( { x_0[i][0]: [(x_0[i][1][j]*(1-w) + x_1[i][1][j]*w) for j in range(len(x_0[i][1]))] })
    interp_transforms = x_t

    return interp_transforms
    
def create_Kd_texture(slang_device, material, scene_dir):
    if 'texture' in material:
        filename = os.path.join(scene_dir, material['texture'])
        rgba = np.asarray(
            Image.open(filename).convert('RGBA'),
            dtype=np.uint8)
    else:
        color = material['Kd']
        rgba = np.array(
            [[[*color, 1.0]]], dtype=np.float32)
        rgba = np.uint8(np.round(np.clip(rgba, 0, 1) * 255))

    height, width = rgba.shape[:2]

    return slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba8_unorm_srgb,
        usage=spy.TextureUsage.shader_resource,
        data=np.array(rgba, dtype=np.uint8, copy=True, order='C').ravel()
    )

# ShadowView structure:
class ShadowView:
    """
    light_matrix: light_proj @ light_view
    map_size: S
    depth_range: f-n, world units
    texel_size: (r-l) / S & (t-b) / S, world units for texture pixels
    """
    def __init__(self,light_matrix,map_size,depth_range,texel_size):
        self.light_matrix = light_matrix
        self.map_size = map_size 
        self.depth_range = depth_range
        self.texel_size = texel_size

def make_shadow_view(light_dir, points_covered, S, depth_points):

    light_dir = np.array(light_dir, dtype=np.float32)
    forward = -1 * light_dir / np.linalg.norm(light_dir);

    # used to compute cross product for right basis vector
    helper = (0,1,0)
    if abs(np.dot(forward,helper)) > 0.99:
        helper = (1,0,0)

    right = np.cross(forward,helper) / np.linalg.norm(np.cross(forward,helper))
    up = np.cross(right,forward)

    light_view = np.array([
        np.append(right,[0]),
        np.append(up,[0]),
        np.append((-1 * forward),[0]),
        [0,0,0,1]
    ], dtype=np.float32)

    pts = np.column_stack((points_covered,[1]*len(points_covered)))
    light_view_points = pts @ np.transpose(light_view)

    depths = np.column_stack((depth_points,[1]*len(depth_points)))
    depth_view_points = depths @ np.transpose(light_view)


    l,r = (light_view_points[:,0]).min(), (light_view_points[:,0]).max()
    b,t = (light_view_points[:,1]).min(), (light_view_points[:,1]).max()
    n,f = (-1 * depth_view_points[:,2]).min(), (-1 * depth_view_points[:,2]).max()

    # widen range slightly
    def widen(a,b):
        return a - (b - a) * 0.01, b + (b - a) * 0.01
    l,r = widen(l,r)
    b,t = widen(b,t)
    n,f = widen(n,f)

    projection = np.array([
        [2 / (r-l),0,0,-1 * (r+l) / (r-l)],
        [0, 2 / (t-b), 0, -1 * (t+b) / (t-b)],
        [0, 0, -1 / (f-n), -1 * n / (f-n)],
        [0, 0, 0, 1]
    ], dtype=np.float32)

    shadowView = ShadowView(projection @ light_view, S, f - n, ((r-l) / S, (t-b)/S))
    return shadowView

def define_splits(num_cascades, shadow_far, shadow_near, split_lambda):
    splits = []
    splits.append(shadow_near)
    for i in range(1, num_cascades):
        log_part = shadow_near * (shadow_far / shadow_near) ** (i / num_cascades)
        uni_part = shadow_near + (shadow_far - shadow_near) * (i / num_cascades)
        splits.append( split_lambda * log_part + (1 - split_lambda) * uni_part )
    splits.append(shadow_far)
    return splits

def slice_corners(cam_to_world, s, a, near_d, far_d):
    corners = []
    for d in (near_d, far_d):
        for sx in (-1, 1):
            for sy in (-1, 1):
                corners.append([sx * s * a * d, sy * s * d, -d])

    corner_array = np.array(corners)
    
    h = np.column_stack((corner_array, [1] * len(corner_array)))
    return (h @ np.transpose(cam_to_world))[:,:3]



def hw5(args):
    slang_device = spy.create_device()
    program = slang_device.load_program(
        "hw5/hw5.slang",
        ["vertex_main", "fragment_main"]
    )

    depth_program = slang_device.load_program(
        "hw5/hw5.slang",
        ["depth_vertex_main", "depth_fragment_main"]
    )

    scene = hw2_scene.parse_scene(args.scene)
    camera = scene.camera
    width = camera.resolution[0]
    height = camera.resolution[1]
    a = width / height

    map_size = 1024
    biasA = 0.08
    biasB = 0.12
    res_factor = 3
    min_size = 2
    num_samples = 16
    min_samples = 2
    use_jitter = 1
    debug_tint = 0
    num_cascades = 3
    shadow_far = 90
    shadow_near = 0.5
    split_lambda = 0.6

    splits = define_splits(num_cascades, shadow_far, shadow_near, split_lambda)
    print(splits)

    # Upload meshes to GPU
    gpu_meshes = []
    for mesh in scene.meshes:
        vertices = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertices, 'float3')
        vertex_normals = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertex_normals, 'float3')
        vertex_uvs = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertex_uvs, 'float2')
        indices_host = np.ascontiguousarray(
            mesh.faces.reshape(-1), dtype=np.uint32)
        indices = slang_device.create_buffer(
            size=indices_host.nbytes,
            usage=spy.BufferUsage.index_buffer,
            data=indices_host
        )

        render_state = spy.RenderState({
            'viewports': [spy.Viewport.from_size(width, height)],
            'scissor_rects': [spy.ScissorRect.from_size(width, height)],
            'index_buffer': spy.BufferOffsetPair(indices),
            'index_format': spy.IndexFormat.uint32,
        })

        shadow_render_state = spy.RenderState({
            'viewports': [spy.Viewport.from_size(map_size, map_size)],
            'scissor_rects': [spy.ScissorRect.from_size(map_size, map_size)],
            'index_buffer': spy.BufferOffsetPair(indices),
            'index_format': spy.IndexFormat.uint32,
        })

        gpu_meshes.append({
            'vertices': vertices,
            'indices': indices,
            'vertex_normals': vertex_normals,
            'vertex_uvs': vertex_uvs,
            'render_state': render_state,
            'shadow_render_state': shadow_render_state
        })

    color_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba32_float,
        usage=(spy.TextureUsage.render_target |
               spy.TextureUsage.shader_resource |
               spy.TextureUsage.copy_source)
    )

    depth_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.d32_float,
        usage=spy.TextureUsage.depth_stencil
    )
    color_view = color_image.create_view()
    depth_view = depth_image.create_view()

    shadow_depth_image = slang_device.create_texture(
        width=map_size,
        height=map_size,
        format=spy.Format.d32_float,
        usage=spy.TextureUsage.depth_stencil | spy.TextureUsage.shader_resource | spy.TextureUsage.copy_source,
        type = spy.TextureType.texture_2d_array,
        array_length = num_cascades
    )
    shadow_depth_list = []
    for i in range(0, num_cascades):
        shadow_depth_list.append(shadow_depth_image.create_view(layer = i, layer_count=1))

    pipeline = slang_device.create_render_pipeline(
        program=program,
        input_layout=None,
        primitive_topology=spy.PrimitiveTopology.triangle_list,
        targets=[
            spy.ColorTargetDesc({"format": color_image.format})
        ],
        depth_stencil=spy.DepthStencilDesc({
            "format": spy.Format.d32_float,
            "depth_test_enable": True,
            "depth_write_enable": True,
            "depth_func": spy.ComparisonFunc.less,
        }),
        rasterizer=spy.RasterizerDesc({
            "cull_mode": spy.CullMode.none
        }),
    )

    shadow_pipeline = slang_device.create_render_pipeline(
        program=depth_program,
        input_layout=None,
        primitive_topology=spy.PrimitiveTopology.triangle_list,
        targets=[],
        depth_stencil=spy.DepthStencilDesc({
            "format": spy.Format.d32_float,
            "depth_test_enable": True,
            "depth_write_enable": True,
            "depth_func": spy.ComparisonFunc.less,
        }),
        rasterizer=spy.RasterizerDesc({
            "cull_mode": spy.CullMode.none
        }),
    )

    render_pass_desc = spy.RenderPassDesc({
        'color_attachments': [
            spy.RenderPassColorAttachment({
                'view': color_view,
                'load_op': spy.LoadOp.clear,
                'store_op': spy.StoreOp.store,
                'clear_value': spy.float4(\
                    scene.background[0],
                    scene.background[1], 
                    scene.background[2], 1.0),
            })
        ],
        'depth_stencil_attachment': spy.RenderPassDepthStencilAttachment({
            'view': depth_view,
            'depth_load_op': spy.LoadOp.clear,
            'depth_store_op': spy.StoreOp.dont_care,
            'depth_clear_value': 1.0,
        }),
    })

    # shadow_render_pass_desc = spy.RenderPassDesc({
    #     'depth_stencil_attachment': spy.RenderPassDepthStencilAttachment({
    #         'view': shadow_depth_view,
    #         'depth_load_op': spy.LoadOp.clear,
    #         'depth_store_op': spy.StoreOp.store,
    #         'depth_clear_value': 1.0,
    #     }),
    # })
    shadow_render_pass_desc = []
    for i in range(0, num_cascades):
        shadow_render_pass_desc.append(spy.RenderPassDesc({
                'depth_stencil_attachment': spy.RenderPassDepthStencilAttachment({
                    'view': shadow_depth_list[i],
                    'depth_load_op': spy.LoadOp.clear,
                    'depth_store_op': spy.StoreOp.store,
                    'depth_clear_value': 1.0,
                }),
            })
        )

    clip_projection = np.array([
        [1 / (camera.s * a), 0, 0, 0],
        [0, 1 / camera.s, 0, 0],
        [0, 0, -1, -camera.z_near],
        [0, 0, -1, 0],
    ], dtype=np.float32)

    Kd_textures = [
        create_Kd_texture(slang_device,
                          mesh.material,
                          os.path.dirname(args.scene))
        for mesh in scene.meshes
    ]

    Kd_sampler = slang_device.create_sampler(min_filter=spy.TextureFilteringMode.point,mag_filter=spy.TextureFilteringMode.point)

    def render_depth_map(command_encoder, shadow_view, model_matrices, pass_desc):
        render_pass = command_encoder.begin_render_pass(pass_desc)
        for mesh, gpu_mesh, M, Kd in zip(scene.meshes, gpu_meshes, model_matrices, Kd_textures):
            cursor = spy.ShaderCursor(render_pass.bind_pipeline(shadow_pipeline))

            cursor.find_field("vertices").write(gpu_mesh['vertices'])
            cursor.find_field("light_MVP").write(spy.float4x4(shadow_view.light_matrix @ M))
            cursor.find_field("Kd_texture").write(Kd)
            cursor.find_field("Kd_sampler").write(Kd_sampler)
            cursor.find_field("vertex_uvs").write(gpu_mesh['vertex_uvs'])

            render_pass.set_render_state(gpu_mesh['shadow_render_state'])
            render_pass.draw_indexed(spy.DrawArguments({
                "vertex_count": 3 * len(mesh.faces),
                "instance_count": 1,
                "start_index_location": 0,
            }))
        render_pass.end()

    def render_frame(command_encoder, t):
        t = t % scene.duration
        # HW 2.7 TODO: compute cam_to_world and view matrix
        # remember to handle animation if keyframes exist

        cam_to_world = camera.cam_to_world
        if camera.transform_keyframes:
            cam_to_world = hw2_scene.compose_transformations(interpolate_transformation(camera.transform_keyframes,t))

        view_matrix = np.linalg.inv(cam_to_world).astype(np.float32)

        model_matrices = []
        for mesh in scene.meshes:
            transform_model_matrix = mesh.model_matrix
            if mesh.transform_keyframes:
                transform_model_matrix = hw2_scene.compose_transformations(interpolate_transformation(mesh.transform_keyframes,t))
            model_matrices.append(np.array(transform_model_matrix,dtype=np.float32))

        world_points = [] # list of N_i x 3 arrays
        for mesh, M in zip(scene.meshes, model_matrices):
            h = np.column_stack((mesh.vertices, [1] * len(mesh.vertices)))
            world_points.append((h @ np.transpose(M))[:,:3])
        points = np.concatenate(world_points,axis=0)

        # corners = slice_corners(cam_to_world, camera.s, a, splits[0], splits[1])
        # print(corners)
        shadow_views = []
        for i in range(num_cascades):
            corners = slice_corners(cam_to_world, camera.s, a, splits[i], splits[i+1])
            view_i = make_shadow_view(scene.light_dir, corners, map_size, points)
            shadow_views.append(view_i)
            # print(shadow_views[i].texel_size)
        
        # shadow_view = make_shadow_view(scene.light_dir, points, map_size, points)
        # print(shadow_view.texel_size)
        for i in range(0, num_cascades):
            render_depth_map(command_encoder, shadow_views[i], model_matrices, shadow_render_pass_desc[i])

        render_pass = command_encoder.begin_render_pass(render_pass_desc)

        for mesh, gpu_mesh, Kd_texture, M in zip(scene.meshes, gpu_meshes, Kd_textures, model_matrices):
            # HW 2.7 TODO: compute the model matrix
            # remember to handle animation if keyframes exist

            model_matrix = M
            normal_matrix = np.linalg.inv(model_matrix[:3, :3]).T
            normal_matrix = np.asarray(normal_matrix, dtype=np.float32)

            MVP = clip_projection @ view_matrix @ model_matrix

            root = render_pass.bind_pipeline(pipeline)
            cursor = spy.ShaderCursor(root)

            cursor.find_field("MVP").write(spy.float4x4(MVP))
            cursor.find_field("model_matrix").write(spy.float4x4(model_matrix))
            cursor.find_field("normal_matrix").write(spy.float3x3(normal_matrix))
            cursor.find_field("vertices").write(gpu_mesh['vertices'])
            cursor.find_field("vertex_normals").write(gpu_mesh['vertex_normals'])
            cursor.find_field("vertex_uvs").write(gpu_mesh['vertex_uvs'])

            cursor.find_field("light_dir").write(spy.float3(scene.light_dir))
            cursor.find_field("light_color").write(spy.float3(scene.light_color))
            cursor.find_field("camera_position").write(
                spy.float3(cam_to_world[:3, 3]))

            cursor.find_field("Kd_texture").write(Kd_texture)
            cursor.find_field("Kd_sampler").write(Kd_sampler)
            cursor.find_field("Ks").write(spy.float3(mesh.material['Ks']))
            cursor.find_field("exponent").write(mesh.material['exponent'])


            for i in range(num_cascades):
                cursor.find_field("shadow_view").find_element(i).find_field("light_matrix").write(spy.float4x4(shadow_views[i].light_matrix))
                cursor.find_field("shadow_view").find_element(i).find_field("map_size").write(int(shadow_views[i].map_size))
                cursor.find_field("shadow_view").find_element(i).find_field("depth_range").write(float(shadow_views[i].depth_range))
                cursor.find_field("shadow_view").find_element(i).find_field("texel_size").write(spy.float2(shadow_views[i].texel_size))
                cursor.find_field("shadow_far").find_element(i).write(float(splits[i + 1]))
            cursor.find_field("shadow_map").write(shadow_depth_image)
            cursor.find_field("biasA").write(biasA)
            cursor.find_field("biasB").write(biasB)
            cursor.find_field("res_factor").write(res_factor)
            cursor.find_field("min_size").write(min_size)
            cursor.find_field("use_jitter").write(use_jitter)
            cursor.find_field("tint").write(debug_tint)
            cursor.find_field("num_samples").write(num_samples)
            cursor.find_field("min_samples").write(min_samples)


            cursor.find_field("camera_forward").write(
                            spy.float3(-cam_to_world[:3, 2]))

            render_pass.set_render_state(gpu_mesh['render_state'])
            render_pass.draw_indexed(spy.DrawArguments({
                "vertex_count": 3 * len(mesh.faces),
                "instance_count": 1,
                "start_index_location": 0,
            }))

        render_pass.end()

    if args.output == None:
        app = window.App(slang_device, color_image)
        vars = {'time': 0.0}
        def update(t, vars):
            vars['time'] = t
            return vars

        def render(command_encoder, vars, img):
            render_frame(command_encoder, vars['time'])

        app.run(vars, render, update)
    else:
        t = args.time % scene.duration if hasattr(args, 'time') else 0.0
        command_encoder = slang_device.create_command_encoder()
        render_frame(command_encoder, t)
        slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        image.save_png(args.output, color_image.to_numpy())

        for i in range(num_cascades):
            depth = shadow_depth_image.to_numpy(layer = i)
            print(depth.shape, depth.dtype, depth.min(), depth.max())
            depth = np.squeeze(depth)
            fg = depth < 1 # boolean mask index of visible
            gray = np.ones((map_size, map_size))
            low, high = depth[fg].min(), depth[fg].max()
            gray[fg] = 0.8 * (depth[fg] - low) / (high - low)
            depth_map = np.array(gray * 255,dtype=np.uint8)

            Image.fromarray(depth_map).save(os.path.splitext(args.output)[0] + "_depth" + str(i) + ".png")

