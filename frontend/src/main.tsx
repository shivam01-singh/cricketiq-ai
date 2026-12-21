import React from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import { MatchProvider } from './state/MatchContext'
import './index.css'

createRoot(document.getElementById('root')!).render(
  <React.StrictMode><MatchProvider><App /></MatchProvider></React.StrictMode>,
)
