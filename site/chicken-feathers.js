import {DoubleSide, Group, Mesh, MeshBasicMaterial, PlaneGeometry, Quaternion, Sprite,
        SpriteMaterial, SRGBColorSpace, TextureLoader} from './terrain/vendor/three.module.js';

let library;
function definitions() {
  library ??= fetch(new URL('./chicken-feathers.json', import.meta.url)).then(response => {
    if (!response.ok) throw new Error('Unable to load the feather motion');
    return response.json();
  }).catch(error => { library = undefined; throw error; });
  return library;
}

// Integrate with the model-viewer version bundled with the gallery. Sprites are
// siblings of the GLB, so camera framing and the model's measured mesh stay intact.
export async function attachFeathers(viewer, src, active) {
  const entry = (await definitions())[src];
  if (!entry || !active()) return;
  const texture = await new TextureLoader().loadAsync(entry.texture);
  if (!active()) { texture.dispose(); return; }
  texture.colorSpace = SRGBColorSpace;
  const scene = viewer[Object.getOwnPropertySymbols(viewer).find(key => key.description === 'scene')];
  const group = new Group();
  group.name = 'Flap feathers';
  scene.target.add(group);
  const plane = new PlaneGeometry(1,1);
  for (const keys of entry.tracks) {
    const options = {map:texture, transparent:true, depthWrite:false, toneMapped:false};
    const feather = keys[0].length === 12
      ? new Mesh(plane, new MeshBasicMaterial({...options, side:DoubleSide}))
      : new Sprite(new SpriteMaterial(options));
    group.add(feather);
  }
  const nextRotation = new Quaternion();
  const previous = scene.onBeforeRender;
  scene.onBeforeRender = function (...args) {
    previous.apply(this,args);
    group.visible = viewer.animationName === 'flap';
    if (!group.visible) return;
    const time = viewer.currentTime;
    entry.tracks.forEach((keys,index) => {
      const feather = group.children[index];
      const right = keys.findIndex(key => key[0] > time);
      feather.visible = right > 0;
      if (!feather.visible) return;
      const a = keys[right-1], b = keys[right];
      const u = (time-a[0])/(b[0]-a[0]);
      const value = i => a[i]+u*(b[i]-a[i]);
      feather.position.set(value(1),value(2),value(3));
      feather.scale.set(value(4),value(5),1);
      if (feather.isSprite) feather.material.rotation = value(6)*Math.PI/180;
      else feather.quaternion.fromArray(a,8).slerp(nextRotation.fromArray(b,8),u);
      feather.material.opacity = value(7);
      feather.updateWorldMatrix(true,false);
    });
  };
  scene.queueRender();
  return () => {
    scene.onBeforeRender = previous;
    group.removeFromParent();
    for (const feather of group.children) feather.material.dispose();
    plane.dispose(); texture.dispose(); scene.queueRender();
  };
}
