import { useEffect, useState } from "react";

export default function App() {
  const [health, setHealth] = useState("checking...");

  useEffect(() => {
    fetch("/health")
      .then((r) => r.json())
      .then((d) => setHealth(d.status))
      .catch(() => setHealth("back end unreachable"));
  }, []);

  return (
    <main style={{ fontFamily: "system-ui", padding: 24 }}>
      <h1>Web Search Chat Agent</h1>
      <p>Back end status: {health}</p>
    </main>
  );
}
