import { AppRoutes } from './routes';

/**
 * Оболочка приложения: только skip-link и маршруты. Провайдер роутера — в
 * `main.tsx`, чтобы тесты могли дать свой `MemoryRouter`.
 */
export function App() {
  return (
    <>
      <a className="skip-link" href="#main">
        к содержимому
      </a>
      <AppRoutes />
    </>
  );
}
