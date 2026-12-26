import {defineConfig} from 'vite'

// The studio and the homepage. Relative links let the homepage be hosted under any path.
export default defineConfig({base:'./',build:{rollupOptions:{input:['index.html','home.html']}}})
