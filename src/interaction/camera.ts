import type { CameraParameters } from '../state';

export type CameraChange = (camera: CameraParameters, reason: string) => void;

export interface CameraControls {
  /** Change the physical minimum radial coordinate, in M. */
  setMinimumDistance: (minimum: number) => void;
  destroy: () => void;
}

interface ActivePointer {
  x: number;
  y: number;
  button: number;
}

const MIN_INCLINATION = 0.008;
const MAX_INCLINATION = Math.PI - 0.008;
const MIN_FOV = 20;
const MAX_FOV = 100;
const MIN_DISTANCE = 3;
const MAX_DISTANCE = 120;

/**
 * Mouse, touch and keyboard navigation. Only the camera is mutated; no UI
 * listeners are installed here. Callers should mirror changes into the panel.
 */
export function attachCameraControls(
  canvas: HTMLCanvasElement,
  camera: CameraParameters,
  onChange: CameraChange,
): CameraControls {
  const pointers = new Map<number, ActivePointer>();
  const keys = new Set<string>();
  const abort = new AbortController();
  const listener = { signal: abort.signal };
  let gesture: 'orbit' | 'pan' | 'pinch' | null = null;
  let pinchDistance = 0;
  let animationFrame = 0;
  let previousTime = 0;
  let minimumDistance = MIN_DISTANCE;

  const emit = (reason: string) => onChange(camera, reason);
  const clampCamera = () => {
    camera.inclination = clamp(camera.inclination, MIN_INCLINATION, MAX_INCLINATION);
    camera.distance = clamp(camera.distance, minimumDistance, MAX_DISTANCE);
    camera.fov = clamp(camera.fov, MIN_FOV, MAX_FOV);
    camera.yaw = wrap(camera.yaw);
    camera.panX = clamp(camera.panX, -1.2, 1.2);
    camera.panY = clamp(camera.panY, -1.2, 1.2);
  };

  const pointerDistance = () => {
    const points = [...pointers.values()];
    return points.length < 2 ? 0 : Math.hypot(points[0].x - points[1].x, points[0].y - points[1].y);
  };

  function pointerDown(event: PointerEvent) {
    if (event.pointerType === 'mouse' && event.button !== 0 && event.button !== 2) return;
    canvas.focus({ preventScroll: true });
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY, button: event.button });
    if (pointers.size === 2) {
      gesture = 'pinch';
      pinchDistance = pointerDistance();
    } else if (pointers.size === 1) {
      gesture = event.button === 2 || event.shiftKey ? 'pan' : 'orbit';
    }
    event.preventDefault();
  }

  function pointerMove(event: PointerEvent) {
    const previous = pointers.get(event.pointerId);
    if (!previous) return;
    const dx = event.clientX - previous.x;
    const dy = event.clientY - previous.y;
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY, button: previous.button });

    if (gesture === 'pinch' && pointers.size >= 2) {
      const nextDistance = pointerDistance();
      if (pinchDistance > 1 && nextDistance > 1) {
        camera.distance *= pinchDistance / nextDistance;
        clampCamera();
        emit('camera.pinch');
      }
      pinchDistance = nextDistance;
    } else if (gesture === 'orbit') {
      const scale = 2.6 / Math.max(320, canvas.clientHeight);
      camera.yaw -= dx * scale;
      camera.inclination -= dy * scale;
      clampCamera();
      emit('camera.orbit');
    } else if (gesture === 'pan') {
      panBy(dx, dy);
      emit('camera.pan');
    }
    event.preventDefault();
  }

  function pointerUp(event: PointerEvent) {
    if (!pointers.has(event.pointerId)) return;
    pointers.delete(event.pointerId);
    if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
    if (pointers.size === 1) {
      const remaining = [...pointers.values()][0];
      gesture = remaining.button === 2 ? 'pan' : 'orbit';
    } else if (pointers.size === 0) gesture = null;
    pinchDistance = pointerDistance();
  }

  function wheel(event: WheelEvent) {
    event.preventDefault();
    // Normalize line/page deltas, then use an exponential for trackpad comfort.
    const unit = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16 : event.deltaMode === WheelEvent.DOM_DELTA_PAGE ? canvas.clientHeight : 1;
    const delta = clamp(event.deltaY * unit, -240, 240);
    camera.distance *= Math.exp(delta * 0.0012);
    clampCamera();
    emit('camera.zoom');
  }

  function panBy(dx: number, dy: number) {
    const radiansPerPixel = camera.fov * Math.PI / 180 / Math.max(240, canvas.clientHeight);
    camera.panX += dx * radiansPerPixel;
    camera.panY += dy * radiansPerPixel;
    clampCamera();
  }

  function keyDown(event: KeyboardEvent) {
    if (event.ctrlKey || event.metaKey || event.altKey || isEditable(event.target)) return;
    const key = event.key.toLowerCase();
    if (!['w', 'a', 's', 'd', 'q', 'e', 'r', 'f', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(key)) return;
    keys.add(key);
    event.preventDefault();
    if (!animationFrame) {
      previousTime = performance.now();
      animationFrame = requestAnimationFrame(tick);
    }
  }

  function keyUp(event: KeyboardEvent) {
    keys.delete(event.key.toLowerCase());
  }

  function clearKeys() {
    keys.clear();
    pointers.clear();
    gesture = null;
  }

  function tick(time: number) {
    animationFrame = 0;
    if (keys.size === 0 || document.hidden) {
      previousTime = 0;
      return;
    }
    const dt = Math.min((time - previousTime) / 1000, 0.05);
    previousTime = time;
    const pixels = 180 * dt;
    const dx = (keys.has('d') || keys.has('arrowright') ? pixels : 0) - (keys.has('a') || keys.has('arrowleft') ? pixels : 0);
    const dy = (keys.has('s') || keys.has('arrowdown') ? pixels : 0) - (keys.has('w') || keys.has('arrowup') ? pixels : 0);
    if (dx || dy) panBy(dx, dy);
    if (keys.has('q')) camera.distance *= Math.exp(-0.65 * dt);
    if (keys.has('e')) camera.distance *= Math.exp(0.65 * dt);
    if (keys.has('r')) camera.fov -= 24 * dt;
    if (keys.has('f')) camera.fov += 24 * dt;
    clampCamera();
    emit('camera.keyboard');
    animationFrame = requestAnimationFrame(tick);
  }

  function contextMenu(event: MouseEvent) { event.preventDefault(); }

  canvas.addEventListener('pointerdown', pointerDown, listener);
  canvas.addEventListener('pointermove', pointerMove, listener);
  canvas.addEventListener('pointerup', pointerUp, listener);
  canvas.addEventListener('pointercancel', pointerUp, listener);
  canvas.addEventListener('lostpointercapture', pointerUp, listener);
  canvas.addEventListener('wheel', wheel, { passive: false, signal: abort.signal });
  canvas.addEventListener('keydown', keyDown, listener);
  canvas.addEventListener('keyup', keyUp, listener);
  canvas.addEventListener('blur', clearKeys, listener);
  canvas.addEventListener('contextmenu', contextMenu, listener);
  window.addEventListener('blur', clearKeys, listener);

  clampCamera();
  return {
    setMinimumDistance(minimum: number) {
      if (Number.isFinite(minimum)) minimumDistance = clamp(minimum, MIN_DISTANCE, MAX_DISTANCE);
    },
    destroy() {
      abort.abort();
      cancelAnimationFrame(animationFrame);
      animationFrame = 0;
      clearKeys();
    },
  };
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function wrap(value: number): number {
  return Math.atan2(Math.sin(value), Math.cos(value));
}

function isEditable(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName));
}
