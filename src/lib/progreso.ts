// Lo que se ha visto de cada clase se guarda solo en este navegador.
export interface Avance { t: number; f: number }
const clave = (asignatura: string) => `avance:${asignatura}`;
export function leer(asignatura: string): Record<string, Avance> {
  try { return JSON.parse(localStorage.getItem(clave(asignatura)) || '{}'); } catch { return {}; }
}
export function anotar(asignatura: string, clase: string, avance: Avance) {
  localStorage.setItem(clave(asignatura), JSON.stringify({ ...leer(asignatura), [clase]: avance }));
}
