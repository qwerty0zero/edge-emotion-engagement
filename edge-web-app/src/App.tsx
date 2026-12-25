export function App() {
  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 flex items-center justify-center p-6">
      <div className="max-w-lg w-full rounded-2xl border border-slate-800 bg-slate-900 p-8 shadow-lg">
        <h1 className="text-2xl font-semibold tracking-tight text-white">
          Edge AI Emotion &amp; Engagement
        </h1>
        <p className="mt-3 text-sm leading-relaxed text-slate-400">
          Client-side browser inference workspace initialized with Vite, React,
          TypeScript, and Tailwind CSS.
        </p>
        <div className="mt-6 flex flex-wrap gap-2 text-xs font-medium text-slate-300">
          <span className="rounded-md bg-slate-800 px-2.5 py-1">
            Lesson Mode
          </span>
          <span className="rounded-md bg-slate-800 px-2.5 py-1">
            Benchmark Mode
          </span>
          <span className="rounded-md bg-slate-800 px-2.5 py-1">
            Zero Backend
          </span>
        </div>
      </div>
    </main>
  );
}

export default App;
