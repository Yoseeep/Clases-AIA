export interface Clase { n: number; slug: string; titulo: string; resumen: string; teoria: string[]; ejercicios: number[] }
export interface Tema { n: number; titulo: string; resumen: string; clases: Clase[] }
export interface Video { segundos: number; subtitulos: boolean; capitulos: { inicio: number; titulo: string }[] }
export interface Asignatura { id: string; nombre: string; siglas: string; orden: number; temas: Tema[]; videos: Record<string, Video> }

const fichas = import.meta.glob<Omit<Asignatura, 'id' | 'videos'>>('../contenido/*/asignatura.json', { eager: true, import: 'default' });
const videos = import.meta.glob<Asignatura['videos']>('../contenido/*/videos.json', { eager: true, import: 'default' });
export const documentos = import.meta.glob<any>('../contenido/*/tema-*/*.md', { eager: true });

export const asignaturas: Asignatura[] = Object.entries(fichas)
  .map(([ruta, ficha]) => ({ ...ficha, id: ruta.split('/')[2], videos: videos[ruta.replace('asignatura', 'videos')] ?? {} }))
  .sort((a, b) => a.orden - b.orden);

export const documento = (a: Asignatura, t: Tema, tipo: string) => documentos[`../contenido/${a.id}/tema-${t.n}/${tipo}.md`];

const raiz = import.meta.env.BASE_URL.replace(/\/$/, '');
export const url = (ruta: string) => `${raiz}/${ruta}`;

export const minutos = (s = 0) => `${Math.round(s / 60)} min`;
export const reloj = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
export const dos = (n: number) => String(n).padStart(2, '0');
