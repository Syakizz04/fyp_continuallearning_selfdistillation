import type { ReactElement } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import { Shell } from './components/Shell'
import { useApp } from './context'
import Accounts from './pages/Accounts'
import History from './pages/History'
import Inventory from './pages/Inventory'
import Models from './pages/Models'
import Overview from './pages/Overview'
import { ProductDetail, ProductList } from './pages/Products'
import Recommendations from './pages/Recommendations'
import Rules from './pages/Rules'
import Simulation from './pages/Simulation'

export default function App() {
  const { canEdit } = useApp()
  const operator = (el: ReactElement) => (canEdit ? el : <Navigate to="/" replace />)
  return (
    <Shell>
      <Routes>
        <Route path="/" element={<Overview />} />
        <Route path="/products" element={<ProductList />} />
        <Route path="/products/:sku" element={<ProductDetail />} />
        <Route path="/recommendations" element={<Recommendations />} />
        <Route path="/rules" element={<Rules />} />
        <Route path="/inventory" element={<Inventory />} />
        <Route path="/models" element={<Models />} />
        <Route path="/history" element={<History />} />
        <Route path="/simulation" element={operator(<Simulation />)} />
        <Route path="/accounts" element={operator(<Accounts />)} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Shell>
  )
}
