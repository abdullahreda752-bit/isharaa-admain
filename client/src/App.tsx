import { Route, Switch } from "wouter";
import Home from "@/pages/Home";
import About from "@/pages/About";
import Alphabet from "@/pages/Alphabet";
import SignDictionary from "@/pages/SignDictionary";
import SpeechTranslator from "@/pages/SpeechTranslator";
import Donate from "@/pages/Donate";
import Review from "@/pages/Review";

function NotFound() {
  return <main className="page-not-found"><a className="brand" href="/"><img src="/ishara-mark.svg" alt="" /><strong>إشارة</strong></a><h1>الصفحة غير موجودة</h1><a className="button button-primary" href="/">العودة للرئيسية</a></main>;
}

export default function App() {
  return <Switch>
    <Route path="/" component={Home} />
    <Route path="/about" component={About} />
    <Route path="/alphabet" component={Alphabet} />
    <Route path="/speech" component={SpeechTranslator} />
    <Route path="/dictionary" component={SignDictionary} />
    <Route path="/donate" component={Donate} />
    <Route path="/review" component={Review} />
    <Route component={NotFound} />
  </Switch>;
}
