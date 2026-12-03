import * as T from './terrain/vendor/three.module.js';

// Draw into model-viewer's own canvas so animation, orbit, comparison and GIF capture
// all see the same material and depth outlines.
export function attachToon(viewer, presets, select) {
  const target = new T.WebGLRenderTarget(1, 1, {depthTexture:new T.DepthTexture(1, 1)});
  const post = new T.Scene();
  const quadCamera = new T.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const colors = {kind:{value:0}, shade:{value:1}, threshold:{value:0}, softness:{value:0},
    tint:{value:new T.Color()}, sun:{value:new T.Vector3(.45,.76,-.65).normalize()}};
  const uniforms = {paint:{value:target.texture}, depths:{value:target.depthTexture},
    pixel:{value:new T.Vector2()}, ink:{value:new T.Color()}, width:{value:0}, planes:{value:new T.Vector2()}};
  const screen = new T.ShaderMaterial({uniforms,depthTest:false,depthWrite:false,
    vertexShader:'varying vec2 v; void main(){v=uv;gl_Position=vec4(position.xy,0.,1.);}',
    fragmentShader:`varying vec2 v; uniform sampler2D paint,depths; uniform vec2 pixel,planes;
      uniform vec3 ink; uniform float width;
      float distanceAt(vec2 uv){float z=texture2D(depths,uv).r;
        return planes.x*planes.y/(planes.y-z*(planes.y-planes.x));}
      void main(){vec4 paintColor=texture2D(paint,v); float z=distanceAt(v); float edge=0.;
        if(paintColor.a>0. && width>0.){for(int i=0;i<8;i++){
          float a=float(i)*.785398; vec2 offset=vec2(cos(a),sin(a))*pixel*max(1.,width);
          edge=max(edge,smoothstep(.016,.032,distanceAt(v+offset)-z));}}
        gl_FragColor=vec4(mix(paintColor.rgb,ink,edge*min(1.,width)),paintColor.a);
        #include <colorspace_fragment>
      }`});
  const quad = new T.Mesh(new T.PlaneGeometry(2,2),screen);
  post.add(quad);
  let renderer,scene,camera;
  const viewport=new T.Vector4();
  const originalShadow=viewer.shadowIntensity;
  const clones=new Map(), bindings=[];
  const composer={
    setRenderer(r){renderer=r;}, setMainCamera(c){camera=c;}, setMainScene(s){scene=s;},
    beforeRender(){}, setSize(){},
    render(){
      renderer.getViewport(viewport);
      const w=Math.max(1,Math.round(viewport.z)), h=Math.max(1,Math.round(viewport.w));
      target.setSize(w,h); uniforms.pixel.value.set(1/w,1/h);
      uniforms.planes.value.set(camera.near,camera.far);
      renderer.setRenderTarget(target); renderer.render(scene,camera);
      renderer.setRenderTarget(null); renderer.setViewport(viewport); renderer.render(post,quadCamera);
    }
  };
  viewer.registerEffectComposer(composer);
  function styled(original){
    if(clones.has(original))return clones.get(original);
    const copy=original.clone();
    copy.onBeforeCompile=shader=>{
      original.onBeforeCompile.call(copy,shader,renderer);
      Object.assign(shader.uniforms,colors);
      shader.fragmentShader=shader.fragmentShader.replace('#include <common>',`#include <common>
        uniform int kind; uniform float shade,threshold,softness; uniform vec3 tint,sun;`)
        .replace('#include <opaque_fragment>',`
          float diffuseAngle=dot(normal,normalize(mat3(viewMatrix)*sun));
          float w=max(softness,fwidth(diffuseAngle));
          float t=smoothstep(threshold-w,threshold+w,diffuseAngle);
          if(kind==2)t=.61*t+.39*smoothstep(threshold+.30-w,threshold+.30+w,diffuseAngle);
          if(kind==3)t=mix(smoothstep(threshold-w*2.6,threshold+w*2.6,diffuseAngle),clamp(diffuseAngle*.5+.5,0.,1.),.32);
          outgoingLight=diffuseColor.rgb*mix(tint*shade,vec3(1.),t);
          #include <opaque_fragment>`);
    };
    copy.customProgramCacheKey=()=>original.customProgramCacheKey()+'-toon-dialogue';
    clones.set(original,copy);return copy;
  }
  scene.model?.traverse(node=>{
    if(node.isMesh) bindings.push([node,node.material,
      Array.isArray(node.material)?node.material.map(styled):styled(node.material)]);
  });
  function apply(){
    const p=presets.looks.find(p=>p.kind===select.value);
    viewer.shadowIntensity=p?0:originalShadow;
    if(p){
      colors.kind.value={cel:1,ink:2,wash:3}[p.kind];colors.shade.value=p.shade;
      colors.threshold.value=p.threshold;colors.softness.value=p.softness;colors.tint.value.set(p.shadowTint);
      uniforms.ink.value.set(p.ink);uniforms.width.value=p.inkWidth*devicePixelRatio;
      viewer.registerEffectComposer(composer);
    }else viewer.unregisterEffectComposer();
    for(const [node,original,material] of bindings)node.material=p?material:original;
    scene.queueRender();
  }
  select.replaceChildren(new Option('Original','original'),...presets.looks.map(p=>new Option(p.name,p.kind)));
  select.value=presets.selected;select.onchange=apply;apply();
  return ()=>{
    select.onchange=null;viewer.unregisterEffectComposer();
    viewer.shadowIntensity=originalShadow;
    for(const [node,original] of bindings)node.material=original;
    clones.forEach(material=>material.dispose());
    quad.geometry.dispose();screen.dispose();target.dispose();scene.queueRender();
  };
}
