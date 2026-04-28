/* eslint-disable @typescript-eslint/no-unused-vars */
import React from "react";
import ReactDOM from "react-dom";
import './main.css';
import { AllBenchmarks } from "./ui/AllBenchmarks";

const App = () => <AllBenchmarks />;

ReactDOM.render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
  document.getElementById("root")
);
