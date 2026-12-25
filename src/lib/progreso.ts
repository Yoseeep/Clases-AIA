// Lo que se ha visto de cada clase se guarda solo en este navegador.
export interface Avance { t: number; f: number }
const CLAVE = 'aia:avance';
export function leer(): Record<string, Avance> {
  try { return JSON.parse(localStorage.getItem(CLAVE) || '{}'); } catch { return {}; }
}
export function anotar(clase: string, avance: Avance) {
  localStorage.setItem(CLAVE, JSON.stringify({ ...leer(), [clase]: avance }));
}
