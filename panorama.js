// Similarity fits from matching skyline features in the 420 × 280 inputs,
// adjacent photographs, and a 3400 × 532 copy of the generated panorama.
// Each row stores the transformed image center, scale and rotation (degrees).
const placements = {
  '0418': [219.41, 242.56, 2.1589, 1.739],
  '0419': [246.25, 242.26, 2.1785, 1.366],
  '0425': [405.95, 238.18, 2.0930, -2.222],
  '0433': [525.73, 253.98, 1.9955, -0.009],
  '0435': [540.77, 254.29, 1.9768, 0.104],
  '0441': [703.46, 274.11, 2.1898, -6.726],
  '0445': [854.65, 211.85, 2.0857, 10.123],
  '0449': [1052.26, 258.24, 1.8415, 1.269],
  '0452': [1222.59, 257.39, 1.6432, 8.356],
  '0457': [1528.97, 254.46, 1.7205, 0.731],
  '0462': [1675.75, 310.56, 0.9832, -3.684],
  '0466': [1796.58, 299.82, 1.0428, -6.471],
  '0471': [2009.46, 279.18, 1.1628, -6.253],
  '0473': [2072.15, 279.56, 1.1745, -8.237],
  '0476': [2232.09, 263.75, 1.1712, -6.501],
  '0481': [2483.18, 254.49, 1.3560, -0.936],
  '0484': [2759.14, 258.48, 1.4756, 2.784],
  '0488': [2883.15, 234.65, 1.6790, -2.455],
  '0489': [2947.65, 234.29, 1.6727, -2.465],
  '0495': [3186.03, 240.20, 1.5220, -2.031],
  '0497': [3199.61, 242.06, 1.9132, -1.090],
  '0503': [3369.32, 248.53, 2.1059, 1.501],
  '0504': [3437.44, 250.03, 2.0937, 1.141],
};

const clampUnit = n => Math.min(1, Math.max(0, n));
function smoothStep(start, end, value) {
  const t = clampUnit((value - start) / (end - start));
  return t * t * (3 - 2 * t);
}
const mix = (a, b, t) => a + (b - a) * t;

// Zero velocity and acceleration at either end of a camera or photo move.
function easeMotion(start, end, value) {
  const t = clampUnit((value - start) / (end - start));
  return t ** 3 * (10 + t * (-15 + 6 * t));
}

// Integrate a smooth velocity ramp so the skyline is readable at cruising speed.
function sweepProgress(start, end, time) {
  const t = clampUnit((time - start) / (end - start));
  const ramp = .24;
  const u = Math.min(t, 1 - t) / ramp;
  if (u >= 1) return (t - ramp / 2) / (1 - ramp);
  const distance = ramp * u ** 3 * (1 - u / 2) / (1 - ramp);
  return t < .5 ? distance : 1 - distance;
}

let viewerLibrary;
function loadViewer() {
  if (window.OpenSeadragon) return Promise.resolve();
  if (!viewerLibrary) viewerLibrary = new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = 'assets/vendor/openseadragon/openseadragon.min.js';
    script.onload = resolve;
    script.onerror = () => { script.remove(); viewerLibrary = null; reject(new Error('Viewer unavailable')); };
    document.head.append(script);
  });
  return viewerLibrary;
}

// Keep the lightweight overview underneath while the visible Deep Zoom tiles arrive.
function createTourTiles(element) {
  let viewer;
  let started = false;
  let bounds;
  function position() {
    if (viewer?.world.getItemCount() && bounds) {
      viewer.viewport.fitBounds(new window.OpenSeadragon.Rect(...bounds), true);
    }
  }
  return (left, top, imageWidth, width, height, visible) => {
    element.style.visibility = visible ? 'visible' : 'hidden';
    if (!visible) return;
    bounds = [-left / imageWidth, -top / imageWidth, width / imageWidth, height / imageWidth];
    if (started) { position(); return; }
    started = true;
    loadViewer().then(() => {
      viewer = window.OpenSeadragon({
        id: element.id, tileSources: 'assets/gallery/shenzhen/panorama.dzi',
        showNavigationControl: false, mouseNavEnabled: false, tabIndex: -1,
        blendTime: .12, animationTime: 0, maxZoomPixelRatio: 2
      });
      viewer.addHandler('open', position);
    }).catch(() => { started = false; });
  };
}

async function setupAssembly() {
  const stage = document.querySelector('.assembly-stage');
  const panorama = stage.querySelector('.assembled-image');
  const planes = stage.querySelector('.input-planes');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const slider = document.querySelector('#assembly-time');
  const button = document.querySelector('#assembly-play');
  const assemblyDuration = 15200;
  const duration = 41900;
  const tourStart = 16000;
  const stitchStart = 7700;
  const firstLanding = 9850;
  const landingSpread = 1650;
  const blendDuration = 540;
  const joinEnd = firstLanding + landingSpread + blendDuration;
  const resultStart = 12500;
  const tileView = createTourTiles(document.querySelector('#tour-tiles'));
  const map = document.querySelector('.tour-map');
  const mapRange = map.querySelector('input');
  const mapWindow = map.querySelector('i');
  const motionButton = map.querySelector('.end-motion');
  const heading = document.querySelector('.opening-heading');
  const assembly = stage.closest('figure');
  const copy = document.querySelector('.film-copy');
  copy.prepend(heading.querySelector('.opening-venue').cloneNode(true));
  const lead = copy.querySelector('.film-line strong');
  const unit = copy.querySelector('.film-line span');
  const subline = copy.querySelector('.film-subline');
  const sources = [...document.querySelectorAll('#gallery-shenzhen li img')];
  const captions = [
    {beat: 'inputs', start: 2700, end: stitchStart, lead: String(sources.length), unit: ' aerial views', sub: ''},
    {beat: 'stitch', start: stitchStart, end: joinEnd, lead: 'Any', unit: 'Stitch', sub: 'Stitching these views into one panorama.'},
    {beat: 'result', start: resultStart, end: 17900, lead: '104.47', unit: ' MP', sub: 'One panorama. 25,846 × 4,042 pixels.'},
    {beat: 'final', start: 40600, lead: 'Any', unit: 'Stitch', sub: heading.querySelector('.opening-subtitle').textContent.trim()}
  ];
  let panOffset = 0;
  let cameraPan = 0;
  let travelWidth = 0;
  let lastCaption;
  const startWithTour = location.hash === '#skyline-tour';
  let time = 0;
  let frame = 0;
  let lastTime = 0;
  let inView = false;
  let wantsPlayback = !motion.matches;
  let width, height;
  const openingPhoto = planes.querySelector('.opening-photo');
  const pixelsPerUnit = Number(openingPhoto.getAttribute('width')) / 420;
  const focusIndex = sources.findIndex(source => source.src.endsWith('/0441.webp'));
  const photos = sources.map((source, i) => {
    const image = i === focusIndex ? openingPhoto : new Image();
    if (i !== focusIndex) {
      image.src = source.src;
      image.alt = '';
    }
    const id = source.src.split('/').pop().split('.')[0];
    const [x, y, scale, angle] = placements[id];
    const location = clampUnit(x / 3400);
    const fromCenter = Math.abs(2 * location - 1);
    const landing = firstLanding + landingSpread * fromCenter;
    return {image, x, y, scale, angle, location, landing};
  });
  const cues = [...document.querySelectorAll('.assembly-chapters button')];
  let orbitOffset = 0;
  let lastChapter = -1;
  let cardOrder = [];

  // Draw a tilted card as one flat layer. Only pass another layer after their
  // screen bounds separate, including when the viewer reverses the orbit.
  function arrangeCards(depths) {
    if (!cardOrder.length) {
      cardOrder = photos.map((_, i) => i).sort((a, b) => depths[a] - depths[b]);
    } else {
      const rects = photos.map(({image}) => image.getBoundingClientRect());
      for (let i = 1; i < cardOrder.length; i++) {
        const id = cardOrder[i];
        const a = rects[id];
        let destination = i;
        for (let j = i - 1; j >= 0; j--) {
          const other = cardOrder[j];
          const b = rects[other];
          if (a.left <= b.right && a.right >= b.left && a.top <= b.bottom && a.bottom >= b.top) break;
          if (depths[id] < depths[other]) destination = j;
        }
        if (destination !== i) {
          cardOrder.splice(i, 1);
          cardOrder.splice(destination, 0, id);
        }
      }
    }
    cardOrder.forEach((id, rank) => {
      const image = photos[id].image;
      if (image.style.zIndex !== String(rank)) image.style.zIndex = String(rank);
    });
  }

  // Project a curved strip of photographic planes. The camera first tracks
  // the stadium photograph, then pulls far enough back to see the whole roll.
  function ribbonPose(index, orbit) {
    const u = index / (photos.length - 1) - .5;
    const theta = u * Math.PI * 2.18;
    const radius = Math.min(width * .31, height * .61);
    const x = Math.sin(theta) * radius + u * width * .41;
    const z = Math.cos(theta) * radius;
    const y = -u * height * .46 + .23 * radius * Math.cos(theta + .65);
    const cameraX = x * Math.cos(orbit) + z * Math.sin(orbit);
    const cameraZ = z * Math.cos(orbit) - x * Math.sin(orbit);
    const perspective = Math.max(width * .77, height * .94);
    const depth = perspective / (perspective - cameraZ);
    const imageWidth = Math.min(Math.max(width * .139, 108), height * .37);
    return {
      x: cameraX * depth, y: y * depth, z: cameraZ, size: Math.min(imageWidth * depth / 420, 1 / window.devicePixelRatio),
      yaw: 61 * Math.sin(theta + orbit), pitch: -11 - 10 * Math.cos(theta),
      roll: -8 + 11 * Math.sin(theta - .65)
    };
  }

  function positionPanorama() {
    const push = easeMotion(14600, 19100, time);
    const outputFit = width * .97;
    const aspect = 25846 / 4042;
    // The broad sweep shows the entire shoreline before returning to the
    // Spring Bamboo tower. Leave room above its tip and to its right for type.
    const cruiseWidth = Math.min(width / .25, Math.max(width / .45, height * aspect));
    const sweep = sweepProgress(19100, 28400, time);
    const returnLeft = easeMotion(28400, 37000, time);
    const close = easeMotion(34600, 40600, time);
    const finalWidth = Math.max(cruiseWidth * 1.24, height * aspect * 1.24);
    const outputWidth = outputFit * (cruiseWidth / outputFit) ** push * (finalWidth / cruiseWidth) ** close;
    const outputHeight = outputWidth / aspect;
    const phase = Math.max(0, time - duration) * 2 * Math.PI / 48000;
    const drift = (1 - Math.cos(phase)) / 2;
    const finalFrame = width / finalWidth;
    const towerLeft = Math.max(0, .071 - .30 * finalFrame) + .20 * finalFrame * drift;
    travelWidth = Math.max(0, outputWidth - width);
    const towerPan = travelWidth ? towerLeft * outputWidth / travelWidth : 0;
    cameraPan = clampUnit(mix(sweep, towerPan, returnLeft) + panOffset);
    const left = (1 - push) * (width - outputFit) / 2 - travelWidth * cameraPan;
    const towerY = .085 + .40 * height * aspect / finalWidth;
    const subjectY = mix(.5, towerY, close);
    const top = height / 2 - outputHeight * subjectY;
    panorama.style.transform = 'translate3d(' + left + 'px,' + top + 'px,0) scale(' + outputWidth / 8192 + ')';
    const touring = time >= tourStart;
    tileView(left, top, outputWidth, width, height, touring);
    map.hidden = !touring;
    if (touring) {
      const mapX = clampUnit(-left / outputWidth);
      const mapY = clampUnit(-top / outputHeight);
      mapWindow.style.left = (mapX * 100) + '%';
      mapWindow.style.top = (mapY * 100) + '%';
      mapWindow.style.width = (Math.min(1 - mapX, width / outputWidth) * 100) + '%';
      mapWindow.style.height = (Math.min(1 - mapY, height / outputHeight) * 100) + '%';
      mapRange.value = Math.round(cameraPan * 1000);
      mapRange.disabled = push < 1;
    }
    stage.classList.toggle('can-pan', touring && push >= 1);

    return {left, top, outputWidth, outputHeight};
  }

  function render() {
    const t = Math.min(time / assemblyDuration, 1);
    const pull = easeMotion(.045, .36, t);
    const orbit = mix(-.82, .54, easeMotion(.09, .61, t)) + orbitOffset;
    const focus = ribbonPose(focusIndex, orbit);
    // Keep the roof in frame and use native pixels wherever the viewport permits.
    const cover = Math.max(width / 420, height / 280);
    const startScale = Math.max(cover, Math.min(width / 270, pixelsPerUnit / window.devicePixelRatio));
    const magnification = Math.exp(Math.log(startScale / focus.size) * (1 - pull));
    const halfWidth = 210 * startScale;
    const halfHeight = 140 * startScale;
    const openingX = Math.min(halfWidth, Math.max(width - halfWidth, width * .5 + 28 * startScale));
    const openingY = Math.min(halfHeight, Math.max(height - halfHeight, height * .54 - 47 * startScale));
    const anchorX = mix(openingX, width * .50, pull);
    const anchorY = mix(openingY, height * .52, pull);
    const {left, top, outputWidth, outputHeight} = positionPanorama();
    const touring = time >= tourStart;
    // The camera stays wide. Bring in the registered result at each photo's
    // destination only when that photo has settled onto the skyline.
    const joining = time >= firstLanding && time < joinEnd;
    panorama.style.opacity = motion.matches ? easeMotion(firstLanding, joinEnd, time) : Number(time >= firstLanding);
    panorama.style.zIndex = joining ? '1' : '';
    if (joining && !motion.matches) {
      const stops = photos.map(({location, landing}) => {
        const opacity = easeMotion(landing, landing + blendDuration, time);
        return 'rgba(0,0,0,' + opacity.toFixed(3) + ') ' + (100 * location).toFixed(2) + '%';
      });
      panorama.style.maskImage = 'linear-gradient(to right,' + stops.join(',') + ')';
    } else {
      panorama.style.maskImage = '';
    }
    const matte = motion.matches ? 0 : easeMotion(firstLanding - 350, joinEnd, time);
    if (matte > 0 && time < joinEnd) {
      planes.style.clipPath = 'inset(' + top * matte + 'px ' + left * matte + 'px)';
    } else {
      planes.style.clipPath = '';
    }
    assembly.style.setProperty('--sky-shade', mix(.78, .12, smoothStep(17800, 19300, time)));
    heading.style.opacity = 1 - smoothStep(2270, 2670, time);
    const caption = captions.find(c => time >= c.start && (c.end === undefined || time < c.end));
    assembly.style.setProperty('--end-shade', caption?.beat === 'final' ? .34 * smoothStep(caption.start, duration, time) : 0);
    if (caption !== lastCaption) {
      copy.hidden = !caption;
      if (caption) {
        copy.dataset.beat = caption.beat;
        lead.textContent = caption.lead;
        unit.textContent = caption.unit;
        subline.textContent = caption.sub;
      }
      lastCaption = caption;
    }
    if (caption) {
      if (caption.beat === 'stitch') {
        copy.style.setProperty('--lift', motion.matches ? 1 : easeMotion(8300, 10000, time));
      }
      const enterDuration = caption.beat === 'final' ? 1100 : 440;
      const enter = smoothStep(caption.start, caption.start + enterDuration, time);
      const exit = caption.end === undefined ? 0 : smoothStep(caption.end - 290, caption.end, time);
      copy.style.opacity = enter * (1 - exit);
      copy.style.setProperty('--arrival', motion.matches ? 0 : 1 - enter);
      subline.style.opacity = smoothStep(caption.start + 160, caption.start + 530, time);
    }
    planes.style.visibility = time >= joinEnd ? 'hidden' : 'visible';
    const depths = [];
    if (time < joinEnd) photos.forEach(({image, x, y, scale, angle, landing}, i) => {
      const pose = ribbonPose(i, orbit);
      const worldX = anchorX + (pose.x - focus.x * (1 - pull)) * magnification;
      const worldY = anchorY + (pose.y - focus.y * (1 - pull)) * magnification;
      const targetX = left + x * outputWidth / 3400;
      const targetY = top + y * outputHeight / 532;
      const align = easeMotion(stitchStart + .48 * (landing - firstLanding), landing, time);
      const arc = Math.min(height * .065, Math.hypot(targetX - worldX, targetY - worldY) * .12);
      const cx = mix(worldX, targetX, align);
      const cy = mix(worldY, targetY, align) - arc * 4 * align * (1 - align);
      const fittedScale = Math.min(scale * outputWidth / 3400, 1 / window.devicePixelRatio);
      const size = mix(pose.size * magnification, fittedScale, align);
      const roll = mix(pose.roll * pull, angle, align);
      const tilt = pull * (1 - align);
      depths[i] = pose.z;
      // Pose coordinates are in thumbnail units. Rasterize the opening tile at its original resolution.
      const ratio = i === focusIndex ? pixelsPerUnit : 1;
      image.style.transform = 'translate3d(' + (cx - 210 * ratio) + 'px,' + (cy - 140 * ratio) + 'px,0) scale(' + (size / ratio) +
        ') perspective(' + (720 * ratio) + 'px) rotateZ(' + roll + 'deg) rotateY(' + pose.yaw * tilt + 'deg) rotateX(' + pose.pitch * tilt + 'deg)';
      const entryStart = .205 + .07 * Math.abs(i - focusIndex) / 17;
      const enter = i === focusIndex ? 1 : smoothStep(entryStart, entryStart + .09, t);
      image.style.opacity = enter;
    });

    // Keep the established order while the ribbon unfolds onto the final image.
    if (depths.length && (!cardOrder.length || (t < .59 && planes.childElementCount))) arrangeCards(depths);

    const chapter = touring ? 3 : t < .25 ? 0 : time < joinEnd ? 1 : 2;
    if (lastChapter !== chapter) {
      cues.forEach((cue, index) => cue.setAttribute('aria-pressed', String(index === chapter)));
      lastChapter = chapter;
    }
    stage.classList.toggle('can-orbit', t >= .29 && t <= .59);
    const progress = clampUnit(time / duration);
    slider.value = Math.round(progress * 1000);
    slider.style.setProperty('--elapsed', (progress * 100) + '%');
    slider.setAttribute('aria-valuetext', cues[chapter].textContent + ', ' + Math.round(progress * 100) + '% of sequence');
    motionButton.hidden = time < duration || motion.matches;
    motionButton.textContent = wantsPlayback ? 'Pause motion' : 'Resume motion';
    button.textContent = time >= duration ? 'Replay' : wantsPlayback ? 'Pause' : 'Play';
    button.setAttribute('aria-label', button.textContent + ' sequence');
  }
  function tick(now) {
    const wasFinished = time >= duration;
    if (lastTime) {
      const elapsed = now - lastTime;
      time += elapsed;
      panOffset *= Math.exp(-elapsed / 850);
    }
    lastTime = now;
    if (time >= duration && motion.matches) { time = duration; wantsPlayback = false; }
    if (wasFinished) positionPanorama();
    else render();
    frame = wantsPlayback ? requestAnimationFrame(tick) : 0;
  }
  function sync() {
    cancelAnimationFrame(frame);
    lastTime = 0;
    render();
    if (wantsPlayback && inView && !document.hidden) frame = requestAnimationFrame(tick);
  }
  function measure() {
    width = stage.clientWidth;
    height = stage.clientHeight;
    render();
  }
  if (location.hash === '#spring-bamboo') time = duration;
  else if (motion.matches) time = 13700;
  else if (startWithTour) time = tourStart;
  else if (location.hash === '#stitch-reveal') time = stitchStart;
  stage.dataset.ready = "";
  measure();
  const controls = assembly.querySelector('.assembly-controls');
  const loading = controls.querySelector('.assembly-loading');
  const showLoading = setTimeout(() => {
    loading.hidden = false;
    controls.dataset.waited = '';
  }, 900);
  const frames = [panorama, ...photos.map(photo => photo.image)];
  let prepared = 0;
  try {
    await Promise.all(frames.map(async image => {
      await image.decode();
      prepared++;
      loading.style.setProperty('--prepared', (100 * prepared / frames.length) + '%');
    }));
  } catch {
    delete stage.dataset.ready;
    copy.hidden = true;
    heading.style.opacity = 1;
    map.hidden = true;
    panorama.style.removeProperty('opacity');
    panorama.style.removeProperty('transform');
    if (panorama.complete && !panorama.naturalWidth) panorama.src = map.querySelector('img').src;
    stage.setAttribute('aria-label', 'Shenzhen panorama');
    loading.querySelector('[role="status"]').textContent = 'Animation unavailable';
    loading.querySelector('.loading-strip').hidden = true;
    loading.hidden = false;
    return;
  } finally {
    clearTimeout(showLoading);
  }
  loading.hidden = true;
  planes.append(...photos.map(photo => photo.image));
  new ResizeObserver(measure).observe(stage);
  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    sync();
  }).observe(stage);
  button.addEventListener('click', () => {
    if (time >= duration) {
      time = 0; orbitOffset = 0; panOffset = 0; cardOrder = []; wantsPlayback = true;
    } else wantsPlayback = !wantsPlayback;
    sync();
  });
  motionButton.addEventListener('click', () => {
    wantsPlayback = !wantsPlayback;
    sync();
  });
  slider.addEventListener('input', () => {
    panOffset = 0;
    time = Number(slider.value) * duration / 1000;
    wantsPlayback = time === duration && !motion.matches;
    sync();
  });
  for (const cue of cues) {
    cue.addEventListener('click', () => {
      time = Number(cue.dataset.cue);
      panOffset = 0;
      wantsPlayback = time === tourStart && !motion.matches;
      orbitOffset = 0;
      sync();
    });
  }
  let drag = null;
  stage.addEventListener('pointerdown', event => {
    if ((!stage.classList.contains('can-orbit') && !stage.classList.contains('can-pan')) || !event.isPrimary || event.button !== 0) return;
    drag = {start: event.clientX, angle: orbitOffset, offset: panOffset, startPan: cameraPan, pan: stage.classList.contains('can-pan'), id: event.pointerId};
    stage.setPointerCapture(event.pointerId);
    wantsPlayback = false;
    sync();
  });
  stage.addEventListener('pointermove', event => {
    if (!drag || drag.id !== event.pointerId) return;
    const dx = event.clientX - drag.start;
    if (drag.pan) panOffset = drag.offset + clampUnit(drag.startPan - dx / Math.max(1, travelWidth)) - drag.startPan;
    else orbitOffset = drag.angle + dx / width * Math.PI * 1.8;
    render();
  });
  stage.addEventListener('lostpointercapture', () => { drag = null; });
  mapRange.addEventListener('input', () => {
    wantsPlayback = false;
    panOffset += Number(mapRange.value) / 1000 - cameraPan;
    sync();
  });
  cues[1].addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    time = Number(cues[1].dataset.cue);
    wantsPlayback = false;
    orbitOffset += event.key === 'ArrowLeft' ? -.16 : .16;
    sync();
  });
  motion.addEventListener('change', () => {
    if (motion.matches) {
      if (time < duration) { time = 13700; panOffset = 0; }
      wantsPlayback = false;
      sync();
    }
  });
  document.addEventListener('visibilitychange', sync);
  document.querySelector('.assembly-transport').hidden = false;
}

function setupZoom() {
  const dialog = document.querySelector('.zoom-dialog');
  let viewer;
  for (const link of document.querySelectorAll('[data-explore]')) {
    link.addEventListener('click', async event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || !dialog.showModal) return;
      event.preventDefault();
      dialog.showModal();
      try {
        await loadViewer();
        if (!dialog.open) return;
        if (!viewer) viewer = window.OpenSeadragon({
          id: 'zoom-surface', tileSources: 'assets/gallery/shenzhen/panorama.dzi',
          showNavigationControl: false, visibilityRatio: .8, maxZoomPixelRatio: 1.5,
          animationTime: matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : .65,
          gestureSettingsMouse: {clickToZoom: true, scrollToZoom: true}
        });
        else viewer.viewport?.goHome(true);
      } catch {
        dialog.close();
        location.assign(link.href);
      }
    });
  }
  dialog.querySelector('[data-close]').addEventListener('click', () => dialog.close());
  for (const button of dialog.querySelectorAll('[data-zoom]')) {
    button.addEventListener('click', () => {
      if (!viewer?.viewport) return;
      const action = button.dataset.zoom;
      if (action === 'home') viewer.viewport.goHome();
      else viewer.viewport.zoomBy(action === 'in' ? 1.8 : 1 / 1.8);
      viewer.viewport.applyConstraints();
    });
  }
}

setupAssembly();
setupZoom();
