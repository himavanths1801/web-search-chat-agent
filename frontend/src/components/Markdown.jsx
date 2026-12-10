import ReactMarkdown from "react-markdown";

// Links in answers always open in a new tab. Raw HTML in the text is not
// rendered (react-markdown's default), so model output cannot inject markup.
const components = {
  a: ({ node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" />,
};

export default function Markdown({ children }) {
  return <ReactMarkdown components={components}>{children}</ReactMarkdown>;
}
