interface Frontmatter {
  title: string;
  description: string;
  date: string;
  draft?: boolean;
  topic?: string;
  sections?: Record<string, string>;
}
interface PostModule {
  frontmatter: Frontmatter;
  Content: any;
  getHeadings: () => { depth: number; slug: string; text: string }[];
}
const modules = import.meta.glob<PostModule>('../content/posts/*.{md,mdx}', { eager: true });

export const posts = Object.entries(modules)
  .filter(([, entry]) => import.meta.env.DEV || entry.frontmatter.draft !== true)
  .map(([path, entry]) => {
    const slug = path.split('/').pop()!.replace(/\.(md|mdx)$/, '');
    const { title, description, date } = entry.frontmatter;
    if (!title || !description || !date || Number.isNaN(Date.parse(String(date)))) {
      throw new Error(`Post ${slug} needs a title, description, and valid date.`);
    }
    const headings = entry.getHeadings().filter(h => h.depth === 2);
    const labels = entry.frontmatter.sections ?? {};
    for (const anchor of Object.keys(labels)) {
      if (!headings.some(h => h.slug === anchor)) {
        throw new Error(`Missing section in ${slug}: #${anchor}`);
      }
    }
    const contents = headings.map(h => ({ slug: h.slug, text: labels[h.slug] ?? h.text }));
    return { ...entry, slug, contents };
  })
  .sort((a, b) => Date.parse(String(b.frontmatter.date)) - Date.parse(String(a.frontmatter.date)));

export function formatDate(date: string, short = false) {
  return new Date(date).toLocaleDateString('en-US', {
    month: short ? 'short' : 'long', day: 'numeric', year: 'numeric', timeZone: 'UTC',
  });
}
