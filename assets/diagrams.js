import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11.17.2/dist/mermaid.esm.min.mjs';

mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: 'neutral' });

const blocks = document.querySelectorAll('pre code.language-mermaid, pre.language-mermaid code');
for (const [index, code] of Array.from(blocks).entries()) {
  const source = code.closest('div.highlighter-rouge') || code.closest('pre');
  const diagram = document.createElement('figure');
  diagram.className = 'diagram';
  source.after(diagram);
  try {
    const { svg } = await mermaid.render(`workshop-diagram-${index}`, code.textContent);
    diagram.innerHTML = svg;
    source.hidden = true;
  } catch (error) {
    diagram.remove();
    console.warn('Showing the diagram as source text.', error);
  }
}
