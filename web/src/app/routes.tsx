import { Navigate, Route, Routes } from 'react-router-dom';

import { HandListPage } from '@/pages/hand-list';
import { HandReplayPage } from '@/pages/hand-replay';

import { NotFoundPage } from './ui/NotFoundPage';

/**
 * Маршруты экрана (§5, §7): SPA-fallback на бэкенде отдаёт index.html для `/` и
 * `/hands/{id}`, поэтому deep link работает без отдельного рендера на сервере.
 */
export function AppRoutes() {
  return (
    <Routes>
      <Route path="/" element={<Navigate to="/hands" replace />} />
      <Route path="/hands" element={<HandListPage />} />
      <Route path="/hands/:handId" element={<HandReplayPage />} />
      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  );
}
