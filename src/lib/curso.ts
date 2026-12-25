import ficha from '../contenido/curso.json';
import fichaVideos from '../contenido/videos.json';

export interface Clase { n: number; slug: string; titulo: string; resumen: string; teoria: string[]; ejercicios: number[] }
export interface Tema { n: number; titulo: string; resumen: string; clases: Clase[] }
export interface Video { segundos: number; subtitulos: boolean; capitulos: { inicio: number; titulo: string }[] }
export type Tipo = 'teoria' | 'ejercicios';

export const temas: Tema[] = ficha.temas;
export const videos: Record<string, Video> = fichaVideos;

const documentos = import.meta.glob<any>('../contenido/tema-*/*.md', { eager: true });
export const documento = (t: Tema, tipo: Tipo) => documentos[`../contenido/tema-${t.n}/${tipo}.md`];

const raiz = import.meta.env.BASE_URL.replace(/\/$/, '');
export const url = (ruta: string) => `${raiz}/${ruta}`;

export const minutos = (s = 0) => `${Math.round(s / 60)} min`;
export const reloj = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
export const dos = (n: number) => String(n).padStart(2, '0');
