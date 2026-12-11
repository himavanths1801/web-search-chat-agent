import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

// Links in answers always open in a new tab. Raw HTML in the text is not
// rendered (react-markdown's default), so model output cannot inject markup.
// remark-gfm adds tables, strikethrough and task lists; wide tables scroll
// sideways instead of breaking the layout.
const components = {
  a: ({ node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" />,
  table: ({ node, ...props }) => (
    <div className="table-wrap">
      <table {...props} />
    </div>
  ),
};

export default function Markdown({ children }) {
  return (
    <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
      {children}
    </ReactMarkdown>
  );
}
