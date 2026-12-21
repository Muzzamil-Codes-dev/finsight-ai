import { useState } from "react";
export function TextLab({ docs }: { docs: boolean }) {
  const [body, set] = useState(""),
    [q, ask] = useState(""),
    [error, fail] = useState("");
  const [results, show] = useState<
    { text: string; source: string; paragraph: number; compound: number }[]
  >([]);
  return (
    <article>
      <h2>{docs ? "Find evidence in a filing" : "Score headlines"}</h2>
      <p>
        {docs
          ? "Paste a filing or leave blank to search bundled documents, including a fictional Apple sample. TF-IDF ranks matching paragraphs locally."
          : "One headline per line, up to 100. VADER scores language from −1 to +1. These scores are separate from model inputs."}
      </p>
      <form
        onSubmit={async (e) => {
          e.preventDefault();
          try {
            const r = await fetch("/api/text", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ body, question: q }),
            });
            if (!r.ok) throw Error();
            const data = await r.json();
            show(data);
            fail(
              data.length ? "" : "No matching passages. Try another phrase.",
            );
          } catch {
            fail("Could not analyse this text. Check the API.");
          }
        }}
      >
        <textarea
          aria-label="Source text"
          required={!docs}
          placeholder={
            docs ? "Paste source text (optional)" : "Paste headlines"
          }
          maxLength={100000}
          value={body}
          onChange={(e) => {
            set(e.target.value);
            show([]);
          }}
        />
        {docs && (
          <input
            required
            maxLength={500}
            aria-label="Question"
            placeholder="What supply chain risks are disclosed?"
            value={q}
            onChange={(e) => {
              ask(e.target.value);
              show([]);
            }}
          />
        )}
        <button className="primary" disabled={docs ? !q.trim() : !body.trim()}>
          {docs ? "Search documents" : "Analyse sentiment"}
        </button>
      </form>
      <p role="status">{error}</p>
      {results.map((r, i) => (
        <section key={i} className="border-t py-4">
          <b>
            {docs
              ? r.source + " · paragraph " + r.paragraph
              : r.compound.toFixed(3)}
          </b>
          <p className="whitespace-pre-wrap wrap-anywhere">{r.text}</p>
        </section>
      ))}
    </article>
  );
}
