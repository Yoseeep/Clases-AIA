# Apuntes AIA

Web estática hecha con [Astro](https://astro.build) con las clases en vídeo, la teoría y los ejercicios resueltos de Ampliación de Inteligencia Artificial, ordenados por temas. Se publica sola en GitHub Pages con cada cambio en `main`.

## Publicarla por primera vez

1. En **Settings > Pages**, elige **GitHub Actions** en *Source*.
2. En **Actions > Publicar en GitHub Pages**, pulsa **Run workflow**.

La dirección es `https://<usuario>.github.io/<repositorio>/`. Funciona con cualquier nombre de repositorio, sin tocar la configuración.

## Verla en tu ordenador

Hace falta Node 22.12 o posterior.

```bash
npm install
npm run dev        # mientras editas
npm run build      # genera dist/ y el índice del buscador
npm run preview    # abre lo compilado, con el buscador
```

## Dónde está cada cosa

```
src/contenido/aia/
  asignatura.json          nombre, temas y clases; qué teoría y ejercicios van con cada clase
  videos.json              duración y capítulos (lo genera el script)
  tema-1/teoria.md
  tema-1/ejercicios.md
  tema-2/figuras/          imágenes que usan los .md de ese tema
public/aia/videos/         01.mp4, 01.vtt (subtítulos) y 01.jpg (portada)
```

## Escribir apuntes

- Los apartados de teoría van numerados: `## 3. Título`, `### 3.1 Título`.
- Los ejercicios se titulan `### Ejercicio 7. Título`.
- Lo que va detrás de `<!-- solución -->` queda oculto hasta pulsar «Ver la solución».
- Las fórmulas se escriben en LaTeX: `$x^2$` en línea, o entre `$$` en su propio bloque.

Si `asignatura.json` cita un apartado o un ejercicio que no existe, la compilación falla y dice cuál.

## Añadir una asignatura

1. Crea `src/contenido/<siglas>/asignatura.json` con la misma forma que la de `aia`.
2. Añade `tema-N/teoria.md` y `tema-N/ejercicios.md`. Un tema puede tener solo uno de los dos.
3. Prepara los vídeos, llamados `NN - título.mp4` (necesita ffmpeg):

   ```bash
   npm run videos -- <siglas> /ruta/a/los/videos
   ```

GitHub Pages admite sitios de hasta 1 GB, y los vídeos de AIA ocupan casi la mitad. Si se queda corto, los vídeos de otras asignaturas tendrán que ir en otro sitio.
