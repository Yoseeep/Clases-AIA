// Adapta el Markdown de los apuntes:
//  - da a cada apartado un identificador estable (s2-4 en teoría, ej-7 en ejercicios);
//  - enlaza cada apartado con la clase en vídeo que lo explica (según asignatura.json);
//  - esconde lo que va detrás de «<!-- solución -->» en un desplegable;
//  - separa las fórmulas unidas con «, \qquad» para que en el móvil bajen de línea;
//  - quita el punto a las listas que ya van con a), b), c);
//  - permite que las tablas anchas se desplacen sin romper la página.
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { toString } from 'mdast-util-to-string';
import { visit, SKIP } from 'unist-util-visit';

const el = (tagName, properties, children) => ({ type: 'element', tagName, properties, children });
const texto = (value) => ({ type: 'text', value });
const esTitulo = (n) => n.type === 'element' && /^h[23]$/.test(n.tagName);
const esSolucion = (n) => (n.type === 'raw' || n.type === 'comment') && /^(<!--)?\s*solución\s*(-->)?$/.test(n.value.trim());

// Corta «a, \qquad b» en [a, b], sin tocar lo que va entre llaves.
function separar(tex) {
  const partes = [];
  let nivel = 0;
  let inicio = 0;
  for (let i = 0; i < tex.length; i++) {
    if (tex[i] === '{') nivel++;
    else if (tex[i] === '}') nivel--;
    const corte = nivel === 0 && tex.slice(i).match(/^,\s*\\q?quad(?![a-zA-Z])/);
    if (!corte) continue;
    partes.push(tex.slice(inicio, i).trim());
    i += corte[0].length - 1;
    inicio = i + 1;
  }
  return [...partes, tex.slice(inicio).trim()];
}

export default function rehypeApuntes({ base = '/' } = {}) {
  const raiz = base.replace(/\/$/, '');
  return (arbol, archivo) => {
    const ruta = archivo.path?.replaceAll('\\', '/').match(/contenido\/([^/]+)\/tema-(\d+)\/(teoria|ejercicios)\.md$/);
    if (!ruta) return;
    const [, asignatura, tema, tipo] = ruta;
    const ficha = JSON.parse(readFileSync(join(dirname(archivo.path), '..', 'asignatura.json'), 'utf8'));
    const clases = ficha.temas.find((t) => t.n === Number(tema)).clases;
    const pendientes = new Set(clases.flatMap((c) => c[tipo].map(String)));

    const salida = [];
    let destino = salida;
    for (const nodo of arbol.children) {
      if (esSolucion(nodo)) {
        const detalle = el('details', { className: ['solucion'] }, [
          el('summary', {}, [el('span', { className: ['ver'] }, [texto('Ver la solución')]), el('span', { className: ['ocultar'] }, [texto('Ocultar la solución')])]),
        ]);
        salida.push(detalle);
        destino = detalle.children;
        continue;
      }
      if (!esTitulo(nodo)) {
        destino.push(nodo);
        continue;
      }
      destino = salida;
      salida.push(nodo);
      const titulo = toString(nodo);
      const numero = tipo === 'teoria' ? titulo.match(/^(\d+(?:\.\d+)?)[. ]/)?.[1] : titulo.match(/^Ejercicio (\d+)/)?.[1];
      if (/^(Parte|Bloque) /.test(titulo)) nodo.properties.className = ['parte'];
      if (!numero) continue;
      nodo.properties.id = tipo === 'teoria' ? `s${numero.replace('.', '-')}` : `ej-${numero}`;
      pendientes.delete(numero);
      const suyas = clases.filter((c) => c[tipo].map(String).includes(numero));
      if (suyas.length) {
        salida.push(
          el('p', { className: ['ver-clase'] }, suyas.map((c) =>
            el('a', { href: `${raiz}/${asignatura}/clases/${c.slug}/` }, [texto(`Clase ${c.n}: ${c.titulo}`)]))),
        );
      }
    }
    if (pendientes.size) throw new Error(`${archivo.path}: asignatura.json cita apartados que no existen: ${[...pendientes].join(', ')}`);
    arbol.children = salida;

    visit(arbol, 'element', (nodo, i, padre) => {
      if (nodo.tagName === 'ul') {
        const puntos = nodo.children.filter((n) => n.tagName === 'li');
        if (puntos.every((li) => /^\s*[a-h]\) /.test(toString(li)))) nodo.properties.className = [...(nodo.properties.className ?? []), 'letras'];
      }
      if (nodo.tagName === 'pre' && nodo.children[0]?.properties?.className?.includes('math-display')) {
        const partes = separar(toString(nodo));
        if (partes.length === 1 || partes.some((p) => /\\(begin|left)\b/.test(p) && !/\\(end|right)\b/.test(p))) return SKIP;
        const formula = (tex) => el('pre', {}, [el('code', nodo.children[0].properties, [texto(tex)])]);
        padre.children[i] = el('div', { className: ['formulas'] }, partes.map(formula));
        return SKIP;
      }
      if (nodo.tagName !== 'table') return;
      padre.children[i] = el('div', { className: ['tabla'], tabIndex: 0 }, [nodo]);
      return SKIP;
    });
  };
}
