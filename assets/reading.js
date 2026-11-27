const progress = document.getElementById('reading-progress-fill');
const header = document.querySelector('.site-header');
const sections = [...document.querySelectorAll('.contents a[href^="#"]')]
  .map((link) => ({ link, heading: document.getElementById(link.hash.slice(1)) }))
  .filter(({ heading }) => heading);

let activeLink;
let framePending = false;

function updateReadingPosition() {
  const distance = document.documentElement.scrollHeight - window.innerHeight;
  const readFraction = distance > 0 ? Math.min(1, Math.max(0, window.scrollY / distance)) : 0;
  progress.style.transform = `scaleX(${readFraction})`;

  const top = header.offsetHeight + 32;
  const current = sections.findLast(({ heading }) => heading.getBoundingClientRect().top <= top);
  if (current?.link !== activeLink) {
    activeLink?.removeAttribute('aria-current');
    activeLink = current?.link;
    activeLink?.setAttribute('aria-current', 'location');
  }
  framePending = false;
}

function scheduleUpdate() {
  if (framePending) return;
  framePending = true;
  window.requestAnimationFrame(updateReadingPosition);
}

window.addEventListener('scroll', scheduleUpdate, { passive: true });
window.addEventListener('resize', scheduleUpdate);
window.addEventListener('load', scheduleUpdate);
scheduleUpdate();

if (navigator.clipboard?.writeText) {
  const languages = ['powershell', 'bash', 'shell', 'sh'];
  const selectors = languages.flatMap((language) => [
    `.language-${language} pre > code`,
    `pre > code.language-${language}`,
  ]);

  for (const code of document.querySelectorAll(selectors.join(', '))) {
    const pre = code.parentElement;
    const terminal = document.createElement('div');
    terminal.className = 'terminal';
    pre.before(terminal);

    const button = document.createElement('button');
    button.className = 'copy-code';
    button.type = 'button';
    button.textContent = 'Copy commands';
    button.setAttribute('aria-live', 'polite');
    let resetLabel;

    button.addEventListener('click', async () => {
      window.clearTimeout(resetLabel);
      try {
        await navigator.clipboard.writeText(code.textContent.trimEnd());
        button.textContent = 'Copied';
      } catch {
        button.textContent = 'Copy failed';
      }
      resetLabel = window.setTimeout(() => { button.textContent = 'Copy commands'; }, 1800);
    });

    terminal.append(button, pre);
  }
}
