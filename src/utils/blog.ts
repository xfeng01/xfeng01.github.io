import type { CollectionEntry } from 'astro:content';

type BlogPost = CollectionEntry<'blog'>;
type BlogLang = 'en' | 'zh';

// 博客页的主题筛选，按这里的顺序显示；每篇文章只归一个主题
export const BLOG_TOPICS = ['Latents', 'Diffusion', 'Efficiency', 'RL', 'Recaps'] as const;
type BlogTopic = (typeof BLOG_TOPICS)[number];

// 列表里主题名的颜色，整页只有这一处用色，所以取偏灰的柔和色。
// 不用蓝色，会被当成链接；Recaps 是汇总，用中性灰
export const TOPIC_COLORS: Record<BlogTopic, string> = {
  Latents: '#96602a',
  Diffusion: '#3f7a74',
  Efficiency: '#75689f',
  RL: '#9c5a70',
  Recaps: '#6b7280',
};

export const getBlogPostLang = (post: BlogPost): BlogLang => post.data.lang ?? 'en';

export const getBlogPostSlug = (post: BlogPost) => post.data.translationKey ?? post.slug;

export const getBlogPostHref = (post: BlogPost) => {
  const slug = getBlogPostSlug(post);

  return getBlogPostLang(post) === 'zh' ? `/blog/zh/${slug}/` : `/blog/${slug}/`;
};
