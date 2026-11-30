function updateComparison(stage, range, leftLabel, rightLabel, position = range.valueAsNumber) {
  const percent = range.valueAsNumber;
  stage.style.setProperty('--split', `${position}%`);
  const label = `${percent}% ${leftLabel}, ${100 - percent}% ${rightLabel}`;
  if (range.getAttribute('aria-valuetext') !== label) range.setAttribute('aria-valuetext', label);
}

function setupPriorPlayer() {
  const player = document.querySelector('.prior-player');
  const video = player.querySelector('video');
  const comparison = document.getElementById('generative-compare');
  const divider = document.getElementById('generative-divider');
  const transport = document.getElementById('prior-play');
  const hint = player.querySelector('.prior-compare-hint');
  const steps = Array.from(player.querySelectorAll('.prior-chapters button'));
  const notes = document.querySelectorAll('.prior-notes section');
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const sweep = 2600;
  let elapsed = 0;
  let frame = 0;
  let revision = 0;
  let playing = false;
  let inView = false;
  let playOnView = true;

  function finished() {
    return !comparison.hidden && divider.valueAsNumber === 0 && elapsed >= sweep;
  }

  function render() {
    const index = comparison.hidden
      ? steps.filter(button => Number(button.dataset.start) <= video.currentTime).length - 1
      : steps.length - 1;
    steps.forEach((button, i) => {
      if (i === index) button.setAttribute('aria-current', 'step');
      else button.removeAttribute('aria-current');
    });
    if (comparison.hidden && Number.isFinite(video.duration)) {
      const start = Number(steps[index].dataset.start);
      const end = Number(steps[index + 1].dataset.start ?? video.duration);
      player.style.setProperty('--chapter-progress', (video.currentTime - start) / (end - start));
    }
    notes[0].toggleAttribute('data-current', comparison.hidden);
    notes[1].toggleAttribute('data-current', !comparison.hidden);
    if (playing) transport.textContent = 'Pause';
    else if (finished()) transport.textContent = 'Replay';
    else if (!comparison.hidden && reduced.matches) transport.textContent = 'Show result';
    else transport.textContent = 'Play';
  }

  function showSplit(percent) {
    divider.value = Math.round(percent);
    updateComparison(comparison, divider, 'geometric projection', 'generated panorama', percent);
    player.style.setProperty('--chapter-progress', 1 - percent / 100);
  }

  function pause() {
    revision++;
    playing = false;
    video.pause();
    cancelAnimationFrame(frame);
    render();
  }

  function selectStep(index) {
    pause();
    const geometry = steps[index].hasAttribute('data-start');
    video.hidden = !geometry;
    comparison.hidden = geometry;
    hint.hidden = geometry;
    if (geometry) {
      const cue = Number(steps[index].dataset.start);
      const time = reduced.matches && index === 2 ? 13.9 : cue;
      if (video.currentTime !== time) video.currentTime = time;
    } else {
      elapsed = 0;
      showSplit(100);
    }
    render();
  }

  async function play() {
    if (finished()) selectStep(0);
    const ticket = ++revision;
    playing = true;
    render();
    try {
      if (comparison.hidden) {
        await video.play();
        return;
      }
      await Promise.all(Array.from(comparison.querySelectorAll('img'), img => img.decode()));
      if (ticket !== revision) return;
      if (reduced.matches) {
        elapsed = sweep;
        showSplit(0);
        pause();
        return;
      }
      const start = performance.now() - elapsed;
      function tick(now) {
        elapsed = Math.min(now - start, sweep);
        showSplit(100 * (1 - elapsed / sweep));
        if (elapsed < sweep) frame = requestAnimationFrame(tick);
        else pause();
      }
      frame = requestAnimationFrame(tick);
    } catch {
      if (ticket === revision) pause();
    }
  }

  function updateVisibility() {
    if (!inView || document.hidden) {
      if (playing) { pause(); playOnView = true; }
    } else if (playOnView && !reduced.matches) {
      playOnView = false;
      play();
    }
  }

  function enterFromHash() {
    if (!['#method-geometry', '#method-generative'].includes(location.hash)) return;
    selectStep(location.hash === '#method-generative' ? 3 : 0);
    playOnView = true;
    updateVisibility();
  }

  transport.addEventListener('click', () => {
    playOnView = false;
    if (playing) pause();
    else play();
  });
  steps.forEach((button, i) => button.addEventListener('click', () => {
    playOnView = false;
    selectStep(i);
    if (!reduced.matches) play();
  }));
  function takeOverDivider() {
    playOnView = false;
    pause();
  }
  divider.addEventListener('pointerdown', takeOverDivider);
  divider.addEventListener('focus', takeOverDivider);
  divider.addEventListener('input', () => {
    takeOverDivider();
    const percent = divider.valueAsNumber;
    elapsed = sweep * (1 - percent / 100);
    showSplit(percent);
    render();
  });
  video.addEventListener('pause', () => {
    if (comparison.hidden && playing && video.paused && !video.ended) pause();
  });
  video.addEventListener('timeupdate', render);
  video.addEventListener('seeked', render);
  video.addEventListener('ended', () => {
    if (!comparison.hidden || !video.ended) return;
    selectStep(steps.length - 1);
    if (!reduced.matches) play();
  });
  reduced.addEventListener('change', () => { playOnView = false; pause(); });
  document.addEventListener('visibilitychange', updateVisibility);
  window.addEventListener('hashchange', enterFromHash);
  video.controls = false;
  player.querySelector('.prior-transport').hidden = false;
  render();
  enterFromHash();
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(([entry]) => {
      inView = entry.intersectionRatio >= 0.5;
      updateVisibility();
    }, { threshold: 0.5 });
    observer.observe(player.querySelector('.prior-stage'));
  }
}

function setupChallengeTabs() {
  const method = document.getElementById('method');
  const list = method.querySelector('.challenge-links');
  const tabs = Array.from(list.querySelectorAll('a'));
  const chapters = tabs.map(tab => {
    const panel = document.getElementById(tab.hash.slice(1));
    const controls = panel.querySelector('.challenge-steps');
    const buttons = Array.from(controls.querySelectorAll('button'));
    const steps = buttons.map(button => document.getElementById(button.getAttribute('aria-controls')));
    return { tab, panel, controls, buttons, steps, current: steps[0] };
  });
  let active = chapters[0];

  function show(chapter, step) {
    active = chapter;
    active.current = step;
    for (const item of chapters) {
      const selected = item === active;
      item.tab.setAttribute('aria-selected', String(selected));
      item.tab.tabIndex = selected ? 0 : -1;
      item.panel.hidden = !selected;
      item.steps.forEach((scene, index) => {
        const current = scene === item.current;
        if (!selected || !current) {
          scene.querySelectorAll('video').forEach(video => {
            if (!video.paused) video.pause();
          });
        }
        scene.hidden = !current;
        if (current) item.buttons[index].setAttribute('aria-current', 'step');
        else item.buttons[index].removeAttribute('aria-current');
      });
    }
  }

  function choose(chapter, step, control) {
    const target = control === chapter.tab && step === chapter.steps[0] ? chapter.panel : step;
    if (location.hash.slice(1) !== target.id) {
      // Remember the current selection even when leaving an unrelated fragment.
      history.replaceState({ ...history.state, challengeStep: active.current.id }, '');
      history.pushState({ challengeStep: step.id, fromChallengeTab: true }, '', '#' + target.id);
    }
    show(chapter, step);
    control.focus({ preventScroll: true });
  }

  function restoreLocation() {
    const target = document.getElementById(location.hash.slice(1));
    const linked = chapters.find(chapter => chapter.panel.contains(target));
    const savedStep = document.getElementById(history.state?.challengeStep);
    const chapter = linked || chapters.find(item => item.steps.includes(savedStep)) || active;
    const linkedStep = chapter.steps.find(step => step.contains(target));
    const step = linkedStep || (chapter.steps.includes(savedStep) && savedStep)
      || (linked ? chapter.steps[0] : chapter.current);
    const needsScroll = linked && (chapter.panel.hidden || step.hidden) && !history.state?.fromChallengeTab;
    show(chapter, step);
    if (needsScroll) target.scrollIntoView({ behavior: 'instant', block: 'start' });
  }

  function enableArrowKeys(controls) {
    controls.forEach((control, i) => control.addEventListener('keydown', event => {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      let next;
      switch (event.key) {
        case 'ArrowRight': next = (i + 1) % controls.length; break;
        case 'ArrowLeft': next = (i + controls.length - 1) % controls.length; break;
        case 'Home': next = 0; break;
        case 'End': next = controls.length - 1; break;
        case ' ':
          if (control.tagName !== 'A') return;
          next = i; break;
        default: return;
      }
      event.preventDefault();
      controls[next].click();
    }));
  }

  list.setAttribute('role', 'tablist');
  list.setAttribute('aria-labelledby', 'challenges-title');
  for (const chapter of chapters) {
    const { tab, panel, controls, buttons, steps } = chapter;
    tab.setAttribute('role', 'tab');
    tab.setAttribute('aria-controls', panel.id);
    panel.setAttribute('role', 'tabpanel');
    panel.setAttribute('aria-labelledby', tab.id);
    panel.tabIndex = 0;
    tab.addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
      event.preventDefault();
      choose(chapter, chapter.current, tab);
    });
    buttons.forEach((button, i) => button.addEventListener('click', () => choose(chapter, steps[i], button)));
    enableArrowKeys(buttons);
    controls.hidden = false;
  }
  enableArrowKeys(tabs);
  restoreLocation();
  method.dataset.challengeTabs = '';
  window.addEventListener('hashchange', restoreLocation);
}

function setupPanorama(gallery) {
  const viewport = gallery.querySelector('.panorama-viewport');
  const map = gallery.querySelector('.panorama-map');
  const range = gallery.querySelector('input[type="range"]');
  const output = gallery.querySelector('output');
  const image = viewport.querySelector('img');
  let position = range.valueAsNumber / 100;

  function updateControls() {
    const percent = Math.round(position * 100);
    range.value = String(percent);
    output.textContent = `${percent}%`;
    range.setAttribute('aria-valuetext', `${percent}% across the panorama`);
    if (viewport.clientWidth > 0) {
      const width = Math.min(1, viewport.clientWidth / viewport.scrollWidth);
      const left = Math.max(0, Math.min(1 - width, viewport.scrollLeft / viewport.scrollWidth));
      map.style.setProperty('--window-width', `${width * 100}%`);
      map.style.setProperty('--window-left', `${left * 100}%`);
    }
  }

  function applyPosition() {
    if (!viewport.clientWidth) return;
    viewport.scrollLeft = position * (viewport.scrollWidth - viewport.clientWidth);
    updateControls();
  }

  function panFromRange() {
    position = range.valueAsNumber / 100;
    applyPosition();
  }

  range.addEventListener('input', panFromRange);
  range.addEventListener('change', panFromRange);

  viewport.addEventListener('scroll', () => {
    const distance = viewport.scrollWidth - viewport.clientWidth;
    if (distance > 0) {
      position = Math.max(0, Math.min(1, viewport.scrollLeft / distance));
      updateControls();
    }
  }, { passive: true });

  function panFromMap(event) {
    const bounds = map.getBoundingClientRect();
    const distance = viewport.scrollWidth - viewport.clientWidth;
    if (!bounds.width || distance <= 0) return;
    const fraction = (event.clientX - bounds.left) / bounds.width;
    const left = fraction * viewport.scrollWidth - viewport.clientWidth / 2;
    position = Math.max(0, Math.min(1, left / distance));
    applyPosition();
  }

  map.addEventListener('pointerdown', (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    map.setPointerCapture(event.pointerId);
    panFromMap(event);
  });

  map.addEventListener('pointermove', (event) => {
    if (map.hasPointerCapture(event.pointerId)) panFromMap(event);
  });

  let drag = null;
  viewport.addEventListener('pointerdown', (event) => {
    if (event.pointerType !== 'mouse' || event.button !== 0) return;
    event.preventDefault();
    viewport.focus({ preventScroll: true });
    viewport.setPointerCapture(event.pointerId);
    drag = { x: event.clientX, scrollLeft: viewport.scrollLeft };
    viewport.setAttribute('data-dragging', '');
  });

  viewport.addEventListener('pointermove', (event) => {
    if (!drag || !viewport.hasPointerCapture(event.pointerId)) return;
    viewport.scrollLeft = drag.scrollLeft + drag.x - event.clientX;
  });

  viewport.addEventListener('lostpointercapture', () => {
    drag = null;
    viewport.removeAttribute('data-dragging');
  });

  image.draggable = false;
  image.addEventListener('load', applyPosition);
  if ('ResizeObserver' in window) {
    const observer = new ResizeObserver(applyPosition);
    observer.observe(viewport);
    observer.observe(image);
  } else {
    window.addEventListener('resize', applyPosition);
  }
  applyPosition();
}

function setupCitation() {
  const button = document.getElementById('copy-citation');
  const citation = document.getElementById('bibtex');
  const label = button.querySelector('[data-copy-label]') || button;
  const initialLabel = label.textContent;
  let reset;

  function selectCitation() {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(citation);
    selection.removeAllRanges();
    selection.addRange(range);
  }

  button.addEventListener('click', async () => {
    let copied = false;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try {
        await navigator.clipboard.writeText(citation.textContent);
        copied = true;
      } catch {
        // Some browsers restrict the clipboard on local pages.
      }
    }
    if (!copied) {
      selectCitation();
      try {
        copied = document.execCommand('copy');
      } catch {
        // Keep the citation selected so a keyboard copy still works.
      }
      if (copied) window.getSelection().removeAllRanges();
    }
    label.textContent = copied ? 'Copied!' : 'Citation selected';
    clearTimeout(reset);
    reset = setTimeout(() => { label.textContent = initialLabel; }, 2400);
  });
}

const roofDivider = document.getElementById('roof-divider');
function updateRoofComparison() {
  updateComparison(roofDivider.closest('.roof-compare'), roofDivider, 'geometric projection', 'AnyStitch');
}
roofDivider.addEventListener('input', updateRoofComparison);
updateRoofComparison();
setupPriorPlayer();
setupHprStages();
setupChallengeTabs();
document.querySelectorAll('.panorama-gallery').forEach(setupPanorama);
setupCitation();

function setupSpatialSequence() {
  const sequence = document.getElementById('spatial-sequence');
  if (!sequence) return;

  const playButton = document.getElementById('spatial-play');
  const buttons = Array.from(document.querySelectorAll('#spatial-steps button'));
  const closeUp = document.getElementById('spatial-current');
  const closeNoise = document.getElementById('spatial-close-noise');
  const canvas = document.getElementById('spatial-canvas');
  const extent = document.getElementById('spatial-extent');
  const tile = document.getElementById('spatial-tile');
  const denoised = document.getElementById('spatial-denoised');
  const activeBox = document.getElementById('spatial-active-box');
  const scene = sequence.closest('.challenge-step');
  const chapter = sequence.closest('.method-chapter');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');

  // Measure positions on the original 8621px panorama. Adjacent windows share 252px.
  const canvasWidth = 8621;
  const windowSize = 1008;
  const centerX = 3806;
  const stride = 756;
  const neighborX = centerX + stride;
  const overlapStart = 1900;
  const expandStart = 4500;
  const bandTime = 280;
  const duration = expandStart + 11 * bandTime + 550;
  const keyframes = { center: 1550, overlap: 4120, outward: duration };
  const descriptions = {
    center: 'The center window on a panorama initialized with noise.',
    overlap: 'The window shifts right. A quarter overlaps the generated center window and supplies memory.',
    outward: 'Generated windows extend alternately left and right from the center.'
  };

  let elapsed = 0;
  let startTime = 0;
  let playing = false;
  let animation = 0;
  let previousState;

  function progress(time, begin, length) {
    const fraction = Math.max(0, Math.min(1, (time - begin) / length));
    return reduced.matches ? Math.floor(fraction) : fraction;
  }

  function render(time) {
    const phase = time < overlapStart ? 'center' : time < expandStart ? 'overlap' : 'outward';
    const state = time >= duration ? 'complete' : phase;
    if (state !== previousState) {
      previousState = state;
      sequence.dataset.phase = phase;
      for (const button of buttons) {
        if (button.dataset.spatialStep === phase) button.setAttribute('aria-current', 'step');
        else button.removeAttribute('aria-current');
      }
      canvas.setAttribute('aria-label', state === 'complete' ? 'The complete panorama generated from 17 views.' : descriptions[phase]);
    }

    const center = phase === 'center';
    const mix = center ? progress(time, 280, 820) : progress(time, overlapStart + 570, 850);
    closeNoise.setAttribute('viewBox', center ? '476 0 126 126' : '570 0 126 126');
    closeNoise.setAttribute('opacity', 1 - mix);
    closeUp.setAttribute('aria-label', (center ? 'Center window' : 'Right-hand neighbor') +
      (mix === 1 ? ' after denoising.' : ' with noisy target tokens.'));
    tile.setAttribute('x', center ? centerX : neighborX);
    denoised.setAttribute('opacity', phase === 'outward' ? 0 : mix);

    const move = progress(time, overlapStart, 360);
    activeBox.setAttribute('x', centerX + stride * move);
    sequence.toggleAttribute('data-shifting', phase === 'overlap' && move < 1);

    let left = centerX;
    let right = centerX;
    if (center && mix === 1) right += windowSize;
    if (phase === 'overlap') right = (mix === 1 ? neighborX : centerX) + windowSize;
    if (phase === 'outward') {
      // After the first pair the slide reveals one extra strip on alternating sides.
      const bands = Math.min(11, (time - expandStart) / bandTime);
      const whole = Math.floor(bands);
      const fraction = reduced.matches ? 0 : bands - whole;
      const leftSteps = Math.ceil(whole / 2) + (whole % 2 === 0 ? fraction : 0);
      const rightSteps = Math.floor(whole / 2) + (whole % 2 === 1 ? fraction : 0);
      left = Math.max(0, centerX - stride * leftSteps);
      right = Math.min(canvasWidth, neighborX + windowSize + stride * rightSteps);
    }
    extent.setAttribute('x', left);
    extent.setAttribute('width', right - left);
  }

  function pause() {
    playing = false;
    cancelAnimationFrame(animation);
    playButton.textContent = elapsed >= duration ? 'Replay sequence' : 'Play sequence';
  }

  function tick(now) {
    elapsed = Math.min(duration, now - startTime);
    render(elapsed);
    if (elapsed >= duration) pause();
    else animation = requestAnimationFrame(tick);
  }

  playButton.addEventListener('click', () => {
    if (playing) return pause();
    if (elapsed >= duration) elapsed = 0;
    playing = true;
    playButton.textContent = 'Pause sequence';
    startTime = performance.now() - elapsed;
    tick(performance.now());
  });
  for (const button of buttons) {
    button.addEventListener('click', () => {
      elapsed = keyframes[button.dataset.spatialStep];
      pause();
      render(elapsed);
    });
  }

  function pauseIfHidden() {
    if (playing && (document.hidden || scene.hidden || chapter.hidden)) pause();
  }
  const observer = new MutationObserver(pauseIfHidden);
  for (const panel of [scene, chapter]) observer.observe(panel, { attributes: true, attributeFilter: ['hidden'] });
  document.addEventListener('visibilitychange', pauseIfHidden);
  render(keyframes.center);
  sequence.querySelector('.spatial-transport').hidden = false;
}

function setupSequencePlayer(buttonId, subject) {
  const button = document.getElementById(buttonId);
  const video = button && document.getElementById(button.getAttribute('aria-controls'));
  if (!video) return;

  // Place transport controls below the image so they don't cover the illustration.
  video.controls = false;
  button.hidden = false;

  function updateLabel() {
    const action = video.ended ? 'Replay' : video.paused ? 'Play' : 'Pause';
    button.textContent = `${action} ${subject}`;
  }

  button.addEventListener('click', async () => {
    if (!video.paused) {
      video.pause();
      return;
    }
    try {
      if (video.ended) video.currentTime = 0;
      await video.play();
    } catch (error) {
      if (error.name === 'AbortError') {
        updateLabel();
        return;
      }
      video.controls = true;
      button.hidden = true;
    }
  });
  for (const event of ['play', 'pause', 'ended']) video.addEventListener(event, updateLabel);
}

function setupHprStages() {
  const picker = document.querySelector('.hpr-stages');
  if (!picker) return;

  const projection = document.getElementById('hpr-stage-projection');
  const attention = document.getElementById('hpr-stage-attention');
  const video = document.getElementById('hpr-motion');

  function followFragment() {
    if (location.hash === '#hpr-attention') {
      attention.checked = true;
      video.pause();
    } else if (location.hash === '#hpr-projection' || location.hash === '#method-hierarchical') {
      projection.checked = true;
    }
  }

  picker.addEventListener('change', event => {
    if (event.target.name !== 'hpr-stage') return;
    if (attention.checked) video.pause();
    const panel = event.target.getAttribute('aria-controls');
    history.replaceState({ ...history.state, challengeStep: 'method-hierarchical' }, '', '#' + panel);
  });
  followFragment();
  window.addEventListener('hashchange', followFragment);
}

function setupHprFilm() {
  const video = document.getElementById('hpr-motion');
  if (!video || !window.ResizeObserver) return;

  const film = video.parentElement;
  const source = video.querySelector('source');
  const widePoster = video.poster;
  let seekTo = 0;

  film.setAttribute('data-at-rest', '');
  video.addEventListener('play', () => film.removeAttribute('data-at-rest'));
  video.addEventListener('ended', () => film.setAttribute('data-at-rest', ''));
  video.addEventListener('loadedmetadata', () => {
    if (seekTo > 0) video.currentTime = Math.min(seekTo, video.duration);
    seekTo = 0;
  });

  // Both cuts share a timeline. Keep the same moment when the figure changes shape.
  new ResizeObserver(([entry]) => {
    const width = entry.contentRect.width;
    const compact = width <= 475;
    if (!width || compact === film.hasAttribute('data-compact')) return;

    const resume = !video.paused;
    if (video.readyState >= HTMLMediaElement.HAVE_METADATA) seekTo = video.currentTime;
    film.toggleAttribute('data-compact', compact);
    video.poster = compact ? video.dataset.compactPoster : widePoster;
    video.src = compact ? source.dataset.compactSrc : source.src;
    if (seekTo > 0) video.preload = 'metadata';
    if (resume) video.play().catch(() => {});
  }).observe(film);
}

setupHprFilm();
setupSpatialSequence();
setupSequencePlayer('projection-play', 'projection');
setupSequencePlayer('hpr-play', 'projection');
