// Prepara los vídeos de una asignatura para la web.
// Uso: node scripts/importar-videos.mjs <asignatura> <carpeta con "NN - título.mp4">
// Por cada vídeo deja en public/<asignatura>/videos/ NN.mp4, NN.vtt y NN.jpg,
// y anota la duración y los capítulos en src/contenido/<asignatura>/videos.json.
// Necesita ffmpeg. La imagen se copia sin tocar; la voz pasa a 80 kb/s mono.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const [asignatura, carpeta] = process.argv.slice(2);
if (!asignatura || !carpeta) {
  console.error('Uso: node scripts/importar-videos.mjs <asignatura> <carpeta>');
  process.exit(1);
}
const salida = join('public', asignatura, 'videos');
const ficha = join('src/contenido', asignatura, 'videos.json');
mkdirSync(salida, { recursive: true });
const datos = existsSync(ficha) ? JSON.parse(readFileSync(ficha, 'utf8')) : {};
const ffmpeg = (...args) => execFileSync('ffmpeg', ['-v', 'error', '-y', ...args]);

for (const archivo of readdirSync(carpeta).sort()) {
  const n = archivo.match(/^(\d+) - .+\.mp4$/)?.[1];
  if (!n) continue;
  const origen = join(carpeta, archivo);
  const info = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-show_format', '-show_chapters', '-show_streams', '-of', 'json', origen]));
  ffmpeg('-i', origen, '-map', '0:v', '-map', '0:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '80k', '-ac', '1', '-map_chapters', '-1', '-movflags', '+faststart', join(salida, `${n}.mp4`));
  ffmpeg('-ss', '6', '-i', origen, '-frames:v', '1', '-vf', 'scale=1280:-2', '-q:v', '4', join(salida, `${n}.jpg`));
  const subtitulos = info.streams.some((s) => s.codec_type === 'subtitle');
  if (subtitulos) ffmpeg('-i', origen, '-map', '0:s:0', join(salida, `${n}.vtt`));
  datos[Number(n)] = {
    segundos: Math.round(Number(info.format.duration)),
    subtitulos,
    capitulos: info.chapters.map((c) => ({ inicio: Math.floor(Number(c.start_time)), titulo: c.tags?.title ?? '' })),
  };
  console.log(archivo);
}
writeFileSync(ficha, JSON.stringify(datos, null, 1) + '\n');
