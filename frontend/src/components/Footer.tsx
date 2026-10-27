export function Footer() {
  return (
    <footer className="border-t border-slate-200 dark:border-slate-800">
      <div className="mx-auto w-full max-w-6xl px-4 py-6 text-center text-sm text-slate-500 dark:text-slate-400">
        <p>
          © {new Date().getFullYear()} CarValuate — Estimates are
          model-generated and illustrative, not offers.
        </p>
      </div>
    </footer>
  )
}
