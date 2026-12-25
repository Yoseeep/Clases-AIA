import { defineConfig } from 'astro/config';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeApuntes from './src/lib/rehype-apuntes.mjs';

// En GitHub Pages el workflow rellena SITE_URL y BASE_PATH con los del repositorio.
const base = process.env.BASE_PATH || '/';

export default defineConfig({
  site: process.env.SITE_URL || 'http://localhost:4321',
  base,
  trailingSlash: 'always',
  markdown: {
    processor: unified({
      smartypants: false,
      remarkPlugins: [remarkMath],
      rehypePlugins: [[rehypeApuntes, { base }], [rehypeKatex, { strict: false, throwOnError: true }]],
    }),
    shikiConfig: { themes: { light: 'github-light', dark: 'gruvbox-dark-medium' }, defaultColor: false },
  },
});
