import React from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App.jsx';
import { Reviewer } from './Reviewer.jsx';
import { TrackClaim } from './TrackClaim.jsx';
import './styles.css';

const Page = { '/': App, '/track': TrackClaim, '/agent': Reviewer }[window.location.pathname] || App;
createRoot(document.getElementById('root')).render(<Page />);
