import { lazy, Suspense } from 'react';
import { Link, Route, Routes } from 'react-router';
import { ProjectPage } from './pages/ProjectPage';

const Studio = lazy(() => import('./studio/Studio'));

function NotFound() {
  return (
    <main className="page not-found">
      <h1>Page not found</h1>
      <p>
        This address doesn't exist. Go to the <Link to="/">project page</Link> or the <Link to="/studio">studio</Link>.
      </p>
    </main>
  );
}

export function App() {
  return (
    <Routes>
      <Route path="/" element={<ProjectPage />} />
      <Route
        path="/studio/*"
        element={
          <Suspense fallback={<div className="studio-loading">Loading the studio…</div>}>
            <Studio />
          </Suspense>
        }
      />
      <Route path="*" element={<NotFound />} />
    </Routes>
  );
}
