// The aurora globe. It pulls in three.js, so only the Globe tab loads this module.
import {
  BackSide, BufferGeometry, CanvasTexture, Color, Float32BufferAttribute, LineBasicMaterial, LineSegments, Mesh, PerspectiveCamera, Raycaster,
  Scene, ShaderMaterial, Sphere, SphereGeometry, Vector2, Vector3, WebGLRenderer,
} from 'three';
import type { Outlines } from './outlines';
import { magneticParallel, MERIDIANS } from './projection';
import { DARK_ALTITUDE, direction, magneticLatitude, ovalEdge, RADIAN, sunDirection, type Vector } from './visibility';

export type GlobeColors = { background: string; land: string; water: string; outline: string; viewLine: string };
/** Where a point is on the canvas, or null behind the globe. */
export type Locate = (latitude: number, longitude: number) => [number, number] | null;
export type AuroraGlobe = {
  update: (time: number, kp: number) => void;
  look: (latitude: number, longitude: number) => void;
  turn: (dx: number, dy: number) => void;
  /** Remembers the current view as the one `turn` counts from. */
  grab: () => void;
  /** Returns false when the globe is already as near or as far as it goes. */
  zoom: (factor: number) => boolean;
  /** Places the labels again when their places change. */
  redraw: () => void;
  pick: (x: number, y: number) => { latitude: number; longitude: number } | null;
  dispose: () => void;
};

const TEXTURE_WIDTH = 4096, CURTAIN_SHELLS = 20;
/** After this many frames in a row slower than this, the device cannot animate the globe without freezing the page. */
const SLOW_FRAMES = 5, SLOW_FRAME_MILLISECONDS = 150;
const limit = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value));

const surfaceVertex = `varying vec2 q; varying vec3 n, a, b;
void main() { q = uv; n = normalize(position); a = normalize(normalMatrix * normal);
  vec4 p = modelViewMatrix * vec4(position, 1.); b = normalize(-p.xyz); gl_Position = projectionMatrix * p; }`;
// Night is a blue tint over the light map, and the limb is slightly darker.
const groundFragment = `uniform sampler2D map; uniform vec3 sun; varying vec2 q; varying vec3 n, a, b;
void main() { float day = smoothstep(-.16, .08, dot(normalize(n), sun)), rim = mix(.86, 1., smoothstep(0., .55, dot(a, b)));
  gl_FragColor = vec4(texture2D(map, q).rgb * mix(vec3(.43, .51, .65), vec3(1.), day) * rim, 1.); }`;
const airFragment = `varying vec3 a, b;
void main() { float f = pow(clamp(-dot(a, b) * 2.8, 0., 1.), 2.); gl_FragColor = vec4(.55, .69, .83, f * .55); }`;
const curtainVertex = `attribute float magnetic; varying vec3 n; varying float latitude;
void main() { n = normalize(position); latitude = magnetic; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`;
// One shell of the curtains. The oval is wider on the night side and its midnight edge follows the same rule as the map.
const curtainFragment = `uniform vec3 sun, pole; uniform float edge, spread, seconds, height; varying vec3 n; varying float latitude;
float folds(float a) { return .5 + .25 * sin(a * 23. + seconds * .25) + .15 * sin(a * 61. - seconds * .4) + .1 * sin(a * 149. + seconds * .7); }
void main() {
  vec3 p = normalize(n); float s = dot(p, pole);
  vec3 flat_ = normalize(p - pole * s), midnight = normalize(-sun + pole * dot(sun, pole)), east = cross(pole, midnight);
  float c = dot(flat_, midnight), a = atan(dot(flat_, east), c), centre = edge + spread + 3. * (1. - c) + .7 * sin(a * 5. + seconds * .12);
  float d = (latitude - centre) / spread, band = exp(-d * d * (d < 0. ? 2.6 : 1.1)) * (.35 + .65 * (.5 + .5 * c));
  float rays = mix(.75, pow(folds(a), 1.5) * 2.2, smoothstep(0., .5, height)), night = smoothstep(.1, -.16, dot(p, sun));
  float alpha = clamp(band * rays * exp(-height * 3.) * night * .34, 0., .6);
  gl_FragColor = vec4(mix(vec3(.16, .93, .56), vec3(.55, .42, .85), smoothstep(.35, 1., height)), alpha); }`;

/**
 * A sphere that carries the absolute magnetic latitude of each vertex. It has faces only where the oval can be:
 * every curtain shell draws it again, which takes most of the time without a graphics card.
 */
function curtainSphere(): SphereGeometry {
  const sphere = new SphereGeometry(1, 120, 90), position = sphere.getAttribute('position');
  const magnetic = Array.from({ length: position.count }, (_, index) => Math.abs(magneticLatitude({
    latitude: Math.asin(limit(position.getY(index), -1, 1)) / RADIAN, longitude: Math.atan2(-position.getZ(index), position.getX(index)) / RADIAN,
  })));
  sphere.setAttribute('magnetic', new Float32BufferAttribute(magnetic, 1));
  // The light fades out within 5° below the edge of the oval, which is lowest at the top of the Kp scale.
  const lowest = ovalEdge(9) - 5, corners = sphere.index!.array, faces: number[] = [];
  for (let index = 0; index < corners.length; index += 3) {
    const face = [...corners.slice(index, index + 3)];
    if (face.some(corner => magnetic[corner] > lowest)) faces.push(...face);
  }
  sphere.setIndex(faces);
  return sphere;
}

/** Draws land on a plate-carrée picture that wraps the sphere. */
function groundTexture(land: Outlines['land'], colors: GlobeColors): CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = TEXTURE_WIDTH;
  canvas.height = TEXTURE_WIDTH / 2;
  const context = canvas.getContext('2d')!;
  context.fillStyle = colors.water;
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = colors.land;
  // Shapes that cross 180° need their other part on the opposite side of the picture.
  for (const shift of [-360, 0, 360]) for (const polygon of land) {
    context.beginPath();
    for (const ring of polygon) {
      ring.forEach(([longitude, latitude], index) => context[index ? 'lineTo' : 'moveTo']((longitude + shift + 180) / 360 * canvas.width, (90 - latitude) / 180 * canvas.height));
      context.closePath();
    }
    context.fill('evenodd');
  }
  const texture = new CanvasTexture(canvas);
  texture.anisotropy = 8;
  return texture;
}

/** Throws where the browser has no WebGL. */
export function createGlobe(canvas: HTMLCanvasElement, outlines: Outlines, colors: GlobeColors, { still, onDraw }: {
  /** The curtains do not move, so the globe draws only when something changes. A slow device ends up here too. */
  still: boolean;
  /** Called after each picture to place labels over it. */
  onDraw: (locate: Locate) => void;
}): AuroraGlobe {
  const renderer = new WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  renderer.setClearColor(colors.background);
  const scene = new Scene(), camera = new PerspectiveCamera(32, 1, .1, 50);
  // The dipole pole, which only tells the midnight side of the oval from its noon side.
  const pole = new Vector3(...direction(80.8, -72.8));
  const shared = { sun: { value: new Vector3(1, 0, 0) }, pole: { value: pole }, edge: { value: 60 }, spread: { value: 3 }, seconds: { value: 0 } };

  const texture = groundTexture(outlines.land, colors);
  scene.add(new Mesh(new SphereGeometry(1, 128, 96), new ShaderMaterial({ uniforms: { ...shared, map: { value: texture } }, vertexShader: surfaceVertex, fragmentShader: groundFragment })));

  function addLines(lines: [number, number][][], radius: number, opacity: number) {
    const positions = lines.flatMap(line => line.slice(1).flatMap((point, index) =>
      [line[index], point].flatMap(([longitude, latitude]) => direction(latitude, longitude).map(value => value * radius))));
    const geometry = new BufferGeometry().setAttribute('position', new Float32BufferAttribute(positions, 3));
    scene.add(new LineSegments(geometry, new LineBasicMaterial({ color: new Color(colors.outline), transparent: true, opacity })));
  }
  const steps = (from: number, to: number, step: number) => Array.from({ length: Math.round((to - from) / step) + 1 }, (_, index) => from + index * step);
  addLines([...steps(-180, 165, 15).map(longitude => steps(-75, 75, 3).map((latitude): [number, number] => [longitude, latitude])),
    ...steps(-75, 75, 15).map(latitude => steps(-180, 180, 3).map((longitude): [number, number] => [longitude, latitude]))], 1.0008, .14);
  addLines(outlines.borders, 1.0012, .35);
  addLines(outlines.coast, 1.0015, .7);

  scene.add(new Mesh(new SphereGeometry(1.05, 96, 64), new ShaderMaterial({ side: BackSide, transparent: true, depthWrite: false, vertexShader: surfaceVertex, fragmentShader: airFragment })));
  const curtain = curtainSphere();
  for (let index = 0; index < CURTAIN_SHELLS; index++) {
    const height = index / (CURTAIN_SHELLS - 1);
    const shell = new Mesh(curtain,
      new ShaderMaterial({ uniforms: { ...shared, height: { value: height } }, transparent: true, depthWrite: false, vertexShader: curtainVertex, fragmentShader: curtainFragment }));
    shell.scale.setScalar(1.004 + height * .05);
    shell.renderOrder = 2 + index;
    scene.add(shell);
  }
  const edgeLine = new LineSegments(new BufferGeometry(), new LineBasicMaterial({ color: new Color(colors.viewLine) }));
  edgeLine.renderOrder = 1;
  scene.add(edgeLine);

  let latitude = 50, longitude = 0, distance = 4.6, width = 0, height = 0, request = 0, onScreen = true;
  let held = { latitude, longitude };
  const point = (target: Vector) => new Vector3(...target);
  const locate: Locate = (atLatitude, atLongitude) => {
    const position = point(direction(atLatitude, atLongitude));
    if (position.dot(camera.position) < 1.04) return null;
    position.project(camera);
    return [(position.x + 1) / 2 * width, (1 - position.y) / 2 * height];
  };
  let animated = !still, slowFrames = 0, previous = 0;
  function draw(milliseconds: number) {
    if (animated) {
      // Browsers may slow the frames of a hidden tab on purpose.
      slowFrames = !document.hidden && milliseconds - previous > SLOW_FRAME_MILLISECONDS ? slowFrames + 1 : 0;
      previous = milliseconds;
      animated = slowFrames < SLOW_FRAMES;
    }
    request = animated && onScreen ? requestAnimationFrame(draw) : 0;
    if (!width) return;
    if (animated) shared.seconds.value = milliseconds / 1000;
    camera.position.copy(point(direction(latitude, longitude))).multiplyScalar(distance);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    renderer.render(scene, camera);
    onDraw(locate);
  }
  const changed = () => { request ||= requestAnimationFrame(draw); };
  const observer = new ResizeObserver(() => {
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    // The panel covers the left side of a wide view, so the globe moves right.
    if (width > 820) camera.setViewOffset(width, height, -width * .1, 0, width, height);
    else camera.clearViewOffset();
    camera.updateProjectionMatrix();
    changed();
  });
  observer.observe(canvas);
  // The animation rests while the globe is scrolled out of view.
  const visibility = new IntersectionObserver(entries => {
    onScreen = entries.at(-1)!.isIntersecting;
    if (onScreen) changed();
  });
  visibility.observe(canvas);
  changed();

  return {
    redraw: changed,
    update(time, kp) {
      const sun = sunDirection(time), edge = ovalEdge(kp);
      shared.sun.value.set(...sun);
      shared.edge.value = edge;
      shared.spread.value = 1.7 + .32 * kp;
      // The edge as a dashed line in both hemispheres, where it is dark.
      const dashes: Vector3[] = [];
      for (const hemisphere of ['north', 'south'] as const) for (const longitude of MERIDIANS) {
        const dash = [longitude, longitude + 1.1].map(end => point(direction(magneticParallel(end, edge, hemisphere), end)));
        if (dash[0].dot(shared.sun.value) < Math.sin(DARK_ALTITUDE * RADIAN)) dashes.push(...dash.map(end => end.multiplyScalar(1.003)));
      }
      edgeLine.geometry.dispose();
      edgeLine.geometry = new BufferGeometry().setFromPoints(dashes);
      changed();
    },
    look(toLatitude, toLongitude) {
      latitude = limit(toLatitude, -70, 70);
      longitude = toLongitude;
      changed();
    },
    grab() { held = { latitude, longitude }; },
    turn(dx, dy) {
      const degrees = .11 * (distance - 1) * 760 / height;
      longitude = held.longitude - dx * degrees / Math.max(.35, Math.cos(latitude * RADIAN));
      latitude = limit(held.latitude + dy * degrees, -85, 85);
      changed();
    },
    zoom(factor) {
      const before = distance;
      distance = limit(distance / factor, 2.4, 7);
      if (distance === before) return false;
      changed();
      return true;
    },
    pick(x, y) {
      const ray = new Raycaster();
      ray.setFromCamera(new Vector2(x / width * 2 - 1, 1 - y / height * 2), camera);
      const hit = ray.ray.intersectSphere(new Sphere(new Vector3(), 1), new Vector3());
      return hit && { latitude: Math.asin(limit(hit.y, -1, 1)) / RADIAN, longitude: Math.atan2(-hit.z, hit.x) / RADIAN };
    },
    dispose() {
      cancelAnimationFrame(request);
      observer.disconnect();
      visibility.disconnect();
      scene.traverse(item => {
        if (item instanceof Mesh || item instanceof LineSegments) {
          item.geometry.dispose();
          item.material.dispose();
        }
      });
      texture.dispose();
      renderer.dispose();
    },
  };
}
