"""Post-skin sleeve contact on the animated coat; all fields live in the blend."""
import bpy
import numpy as np

def install(obj):
    me=obj.data
    xyz=np.array([v.co[:] for v in me.vertices])
    groups={g.name:g.index for g in obj.vertex_groups}
    weights={n:np.zeros(len(xyz)) for n in ['layer_coat','spine_01','spine_02','spine_03','pelvis','upperarm_l','upperarm_r','lowerarm_l','lowerarm_r','hand_l','hand_r']}
    by_index={groups[n]:v for n,v in weights.items()}
    for v in me.vertices:
        for g in v.groups:
            if g.group in by_index:by_index[g.group][v.index]=g.weight
    torso=sum(weights[n] for n in ['spine_01','spine_02','spine_03','pelvis'])
    faces=np.zeros(len(me.polygons),bool)
    for poly in me.polygons:
        vi=list(poly.vertices)
        faces[poly.index]=(min(weights['layer_coat'][vi])>.5 and torso[vi].mean()>.76 and .60<xyz[vi,2].mean()<1.34)
    field=me.attributes.new('Coat rib surface','BOOLEAN','FACE')
    field.data.foreach_set('value',faces)
    for side in 'lr':
        w=sum(weights[n+'_'+side] for n in ['upperarm','lowerarm','hand'])
        # Smoothly release the armpit seam and collar, which are contiguous
        # with the rib panel. The entire free sleeve is eligible for contact.
        mask=np.clip((w-.46)/.31,0.,1)*np.clip((1.35-xyz[:,2])/.071,0.,1)*weights['layer_coat']
        field=me.attributes.new('Free sleeve '+side,'FLOAT','POINT')
        field.data.foreach_set('value',mask.astype(np.float32))
    tree=bpy.data.node_groups.new('Coat | sleeve against rib panel','GeometryNodeTree')
    for kind in ['INPUT','OUTPUT']:
        tree.interface.new_socket(name='Geometry',in_out=kind,socket_type='NodeSocketGeometry')
    nodes,links=tree.nodes,tree.links
    def node(kind,label):
        o=nodes.new(kind);o.label=label;return o
    def plug(value,socket):
        if isinstance(value,bpy.types.NodeSocket):links.new(value,socket)
        else:socket.default_value=value
    def attr(name,kind):
        o=node('GeometryNodeInputNamedAttribute',name);o.data_type=kind
        o.inputs['Name'].default_value=name
        return o.outputs['Attribute']
    def calc(op,a,b):
        o=node('ShaderNodeMath',op.title());o.operation=op;plug(a,o.inputs[0]);plug(b,o.inputs[1]);return o.outputs[0]
    def vec(op,a,b):
        o=node('ShaderNodeVectorMath',op.title());o.operation=op;plug(a,o.inputs[0]);plug(b,o.inputs[1]);return o.outputs[0]
    def axis(socket,k):
        o=node('ShaderNodeSeparateXYZ','Position');plug(socket,o.inputs[0]);return o.outputs[k]
    geo=node('NodeGroupInput','Skinned coat').outputs['Geometry']
    ribs=node('GeometryNodeSeparateGeometry','Rib collision surface');ribs.domain='FACE'
    plug(geo,ribs.inputs['Geometry']);plug(attr('Coat rib surface','BOOLEAN'),ribs.inputs['Selection'])
    pos=node('GeometryNodeInputPosition','Deformed position').outputs[0]
    def cast(origin,sign):
        ray=node('GeometryNodeRaycast','Rib surface');ray.data_type='FLOAT'
        plug(ribs.outputs['Selection'],ray.inputs['Target Geometry']);plug(origin,ray.inputs['Source Position'])
        plug((-sign,0.,0.),ray.inputs['Ray Direction']);plug(2.,ray.inputs['Ray Length'])
        offset=calc('MULTIPLY',calc('SUBTRACT',axis(ray.outputs['Hit Position'],0),axis(pos,0)),sign)
        return calc('MULTIPLY',ray.outputs['Is Hit'],calc('MAXIMUM',0.,calc('ADD',offset,.004)))
    for side,sign in [('l',1),('r',-1)]:
        # Neighbouring rays cover triangles grazing the rib silhouette.
        gaps=[cast(vec('ADD',pos,(sign*.8,y,z)),sign) for y,z in [(0,0),(.009,0),(-.009,0),(0,.009),(0,-.009)]]
        depth=gaps[0]
        for gap in gaps[1:]:depth=calc('MAXIMUM',depth,gap)
        dx=calc('MULTIPLY',calc('MULTIPLY',attr('Free sleeve '+side,'FLOAT'),depth),sign)
        offset=node('ShaderNodeCombineXYZ','Medial sleeve compression');plug(dx,offset.inputs[0])
        move=node('GeometryNodeSetPosition','Sleeve contact '+side);plug(geo,move.inputs['Geometry']);plug(attr('Free sleeve '+side,'FLOAT'),move.inputs['Selection']);plug(offset.outputs[0],move.inputs['Offset']);geo=move.outputs[0]
    plug(geo,node('NodeGroupOutput','Contact-corrected coat').inputs['Geometry'])
    mod=obj.modifiers.new('Coat | sleeve contact','NODES');mod.node_group=tree

def bake_front_contact(obj,arm,scene,work,repo,actor):
    """Pack per-pose, gradient-bounded contact into an absolute shape-key carrier."""
    import subprocess
    from pathlib import Path
    me=obj.data
    group=obj.vertex_groups['layer_coat'].index
    vi=np.array([v.index for v in me.vertices if any(g.group==group and g.weight>.5 for g in v.groups)])
    rev=np.full(len(me.vertices),-1,np.int32);rev[vi]=np.arange(len(vi))
    rest=np.array([me.vertices[int(i)].co[:] for i in vi])
    e=rev[np.array([edge.vertices[:] for edge in me.edges])]
    e=e[(e>=0).all(1)]
    from knee_drape import measure
    raw,directions=measure(obj,arm,scene,vi,np.arange(scene.frame_end))
    tmp=work/'tmp'/actor
    tmp.mkdir(parents=True,exist_ok=True)
    inp=tmp/'hem_contacts.npz';result=tmp/'hem_smoothed.npy'
    np.savez(inp,rest=rest,edges=e,raw=raw,directions=directions)
    subprocess.run([str(repo/'.venv/bin/python'),str(work/'drape_field.py'),str(inp),str(result)],check=True)
    field=np.load(result)
    active=np.max(abs(field),axis=(0,2))>.00002
    ix=vi[active];field=field[:,active]
    # Sample a compact animated point table in mesh-local space after skinning.
    data=bpy.data.meshes.new('Wool contact samples')
    data.from_pydata([(0.,0.,0.)]*len(ix),[],[])
    carrier=bpy.data.objects.new('Wool contact samples',data)
    scene.collection.objects.link(carrier)
    carrier.hide_render=True
    co=np.zeros((len(ix),3),np.float32)
    for k,row in enumerate(field):
        shape=carrier.shape_key_add(name='Basis' if k==0 else f'Pose {k+1}',from_mix=False)
        data.shape_keys.use_relative=False
        shape.interpolation='KEY_LINEAR'
        co[:]=row
        shape.data.foreach_set('co',co.ravel())
    driver=data.shape_keys.driver_add('eval_time').driver
    driver.expression='(frame-1)*10'
    index=me.attributes.new('Wool sample index','INT','POINT')
    lookup=np.full(len(me.vertices),-1,np.int32);lookup[ix]=np.arange(len(ix))
    index.data.foreach_set('value',lookup)
    tree=bpy.data.node_groups.new('Coat | measured front drape','GeometryNodeTree')
    for io in ['INPUT','OUTPUT']:tree.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
    nodes=tree.nodes;link=tree.links.new
    geo=nodes.new('NodeGroupInput').outputs[0]
    source=nodes.new('GeometryNodeObjectInfo');source.inputs['Object'].default_value=carrier
    index=nodes.new('GeometryNodeInputNamedAttribute');index.data_type='INT';index.inputs['Name'].default_value='Wool sample index'
    sample=nodes.new('GeometryNodeSampleIndex');sample.data_type='FLOAT_VECTOR';sample.domain='POINT'
    link(source.outputs['Geometry'],sample.inputs['Geometry'])
    link(nodes.new('GeometryNodeInputPosition').outputs[0],sample.inputs['Value'])
    link(index.outputs['Attribute'],sample.inputs['Index'])
    use=nodes.new('ShaderNodeMath');use.operation='GREATER_THAN';use.inputs[1].default_value=-.5
    link(index.outputs['Attribute'],use.inputs[0])
    scale=nodes.new('ShaderNodeVectorMath');scale.operation='SCALE';link(sample.outputs['Value'],scale.inputs[0])
    drive=scale.inputs['Scale'].driver_add('default_value').driver
    v=drive.variables.new();v.name='rest';v.type='SINGLE_PROP';v.targets[0].id_type='ARMATURE';v.targets[0].id=arm.data;v.targets[0].data_path='pose_position'
    drive.expression='1-rest'
    move=nodes.new('GeometryNodeSetPosition');link(geo,move.inputs['Geometry']);link(use.outputs[0],move.inputs['Selection']);link(scale.outputs[0],move.inputs['Offset'])
    link(move.outputs[0],nodes.new('NodeGroupOutput').inputs[0])
    mod=obj.modifiers.new('Coat | measured front drape','NODES');mod.node_group=tree
    scene.frame_set(1);bpy.context.view_layer.update()
    print('Packed front-panel drape',len(ix),'points',len(field),'poses, max',float(np.linalg.norm(field,axis=2).max()),flush=True)
