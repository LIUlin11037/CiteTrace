declare module 'markdown-it-footnote' {
  import type MarkdownIt from 'markdown-it'

  interface FootnoteOptions {
    docTitle?: string
    docLabel?: string
    linkTitle?: string
    captionLabel?: string
  }

  export default function footnotePlugin(md: MarkdownIt, options?: FootnoteOptions): void
}
