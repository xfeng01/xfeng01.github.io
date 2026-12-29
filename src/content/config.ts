import { defineCollection, z } from 'astro:content';
import { BLOG_TOPICS } from '../utils/blog';

const aboutCollection = defineCollection({
  type: 'content',
  schema: z.object({}),
});

const projectsCollection = defineCollection({
  type: 'content',
  schema: z.object({
    title: z.string(),
    authors: z.array(z.string()),
    coFirstAuthors: z.array(z.string()).optional(),
    pub: z.string(),
    date: z.date(),
    description: z.string().optional(),
    image: z.string().optional(),
  paper: z.string().optional(),
    code: z.string().optional(),
    models: z.string().optional(),
    poster: z.string().optional(),
    blog: z.string().optional(),
    page: z.string().optional(),
  }),
});

const blogCollection = defineCollection({
  type: 'content',
  schema: z.object({
    title: z.string(),
    description: z.string(),
    date: z.date(),
    updatedDate: z.date().optional(),
    draft: z.boolean().optional(),
    lang: z.enum(['en', 'zh']).default('en'),
    translationKey: z.string().optional(),
    tags: z.array(z.string()).optional(),
    // 博客页的主题标签和筛选；只看英文版本
    topic: z.enum(BLOG_TOPICS).optional(),
    // 出现在首页 Selected Writing 里；只看英文版本
    featured: z.boolean().optional(),
  }),
});

export const collections = {
  'about': aboutCollection,
  'projects': projectsCollection,
  'blog': blogCollection,
};
