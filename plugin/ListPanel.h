#pragma once
// A list over the whole window: the dice's prompts, or the saved kits.
#include "Controls.h"

#include <vector>

namespace ui {

class ListPanel : public IControl {
public:
  struct Content {
    std::string title, help;
    std::vector<std::string> rows;
    std::string empty;       // shown instead of rows
    int marked = -1;         // the row in use
    bool removable = false;  // rows get an x
    std::string choice;      // a menu at the top right, when it is not empty
    std::string entry, name; // hints for the text entry at the bottom and for naming a list
    std::string action;      // the button beside the entry
  };
  struct Actions {
    std::function<Content()> content;
    std::function<void(int)> pick, remove;
    std::function<void(const std::string&)> enter, named;
    std::function<void()> act;
    std::function<void(IPopupMenu&)> menu;
    std::function<bool(int)> chosen; // true to ask for a name
  };

  ListPanel(const IRECT& window, Actions actions) : IControl(window), actions_(std::move(actions)) { SetTextEntryLength(240); }

  void Open() {
    offset_ = 0;
    naming_ = false;
    Refresh();
    Hide(false);
  }
  void Refresh() {
    content_ = actions_.content();
    offset_ = std::clamp(offset_, 0, std::max(0, static_cast<int>(content_.rows.size()) - visible));
    SetDirty(false);
  }

  void Draw(IGraphics& g) override {
    g.FillRect(IColor(215, 0, 0, 0), mRECT);
    const auto box = panel();
    g.FillRoundRect(PanelDark(), box, corner);
    g.DrawRoundRect(Frame(), box, corner);
    g.DrawText(Label(18.f, COLOR_WHITE), content_.title.c_str(), inner().GetFromTop(28));
    g.DrawText(Label(10.5f, TextFaint()), content_.help.c_str(), IRECT(inner().L, inner().T + 32, inner().R, inner().T + 48));
    if (!content_.choice.empty()) {
      button(g, choice(), "", over_ == Choice);
      const IText style = Label(11.f, over_ == Choice ? COLOR_BLACK : COLOR_WHITE);
      g.DrawText(style, FitText(g, style, content_.choice, choice().W() - 32).c_str(), choice().GetReducedFromLeft(9));
      const float x = choice().R - 12, y = choice().MH();
      g.FillTriangle(over_ == Choice ? COLOR_BLACK : Red(), x - 4, y - 2, x + 4, y - 2, x, y + 3);
    }
    if (content_.rows.empty()) g.DrawText(Label(12.f, TextFaint(), EAlign::Center), content_.empty.c_str(), list());
    for (int i = 0; i < visible && offset_ + i < static_cast<int>(content_.rows.size()); i++) {
      const auto area = row(i);
      const bool over = over_ == i, marked = offset_ + i == content_.marked;
      if (over) g.FillRoundRect(ButtonFill(), area, 3.f);
      if (marked) g.FillRect(Red(), area.GetFromLeft(2.f).GetVPadded(-4.f));
      const IText style = Label(12.f, over || marked ? COLOR_WHITE : TextDim());
      g.DrawText(style, FitText(g, style, content_.rows[offset_ + i], area.W() - 44).c_str(), area.GetReducedFromLeft(10));
      if (over && content_.removable) {
        const auto cross = remove(i).GetCentredInside(8.f);
        const IColor color = overRemove_ ? Red() : TextDim();
        g.DrawLine(color, cross.L, cross.T, cross.R, cross.B, nullptr, 1.5f);
        g.DrawLine(color, cross.L, cross.B, cross.R, cross.T, nullptr, 1.5f);
      }
    }
    if (const int count = static_cast<int>(content_.rows.size()); count > visible) {
      const auto track = list().GetFromRight(3);
      const float size = track.H() * visible / count, top = track.T + track.H() * offset_ / count;
      g.FillRoundRect(Frame(), IRECT(track.L, top, track.R, top + size), 1.5f);
    }
    g.FillRoundRect(ButtonFill(), entry(), 3.f);
    g.DrawRoundRect(over_ == Entry ? Red() : Frame(), entry(), 3.f);
    g.DrawText(Label(12.f), content_.entry.c_str(), entry().GetReducedFromLeft(9));
    button(g, act(), content_.action.c_str(), over_ == Act);
    button(g, done(), "done", over_ == Done);
  }

  void OnMouseOver(float x, float y, const IMouseMod&) override {
    const int over = at(x, y);
    const bool cross = over >= 0 && content_.removable && remove(over).Contains(x, y);
    if (over == over_ && cross == overRemove_) return;
    over_ = over, overRemove_ = cross;
    SetDirty(false);
  }
  void OnMouseOut() override {
    over_ = Nothing;
    SetDirty(false);
  }
  void OnMouseWheel(float, float, const IMouseMod&, float d) override {
    offset_ -= d > 0 ? 3 : -3;
    Refresh();
  }
  void OnMouseDown(float x, float y, const IMouseMod& mod) override {
    if (!mod.L) return;
    const int hit = at(x, y);
    naming_ = false;
    if (hit == Entry) GetUI()->CreateTextEntry(*this, entryStyle(), entry().GetReducedFromLeft(5), "");
    else if (hit == Choice) {
      menu_.Clear();
      actions_.menu(menu_);
      GetUI()->CreatePopupMenu(*this, menu_, choice());
    } else if (hit == Done || !panel().Contains(x, y)) Hide(true);
    else if (hit == Act) actions_.act();
    else if (hit >= 0) (content_.removable && remove(hit).Contains(x, y) ? actions_.remove : actions_.pick)(offset_ + hit);
    if (!IsHidden()) Refresh();
  }
  void OnPopupMenuSelection(IPopupMenu* menu, int) override {
    if (!menu || menu->GetChosenItemIdx() < 0) return;
    naming_ = actions_.chosen(menu->GetChosenItemIdx());
    offset_ = 0;
    Refresh();
    if (naming_) GetUI()->CreateTextEntry(*this, entryStyle(), choice(), content_.name.c_str());
  }
  void OnTextEntryCompletion(const char* text, int) override {
    const bool naming = naming_;
    naming_ = false;
    if (*text) (naming ? actions_.named : actions_.enter)(text);
    Refresh();
    if (!naming) offset_ = std::max(0, static_cast<int>(content_.rows.size()) - visible); // show the new row
  }

private:
  enum { Nothing = -1, Entry = -2, Act = -3, Done = -4, Choice = -5 };
  static constexpr int visible = 15;
  static constexpr float rowHeight = 25;

  static IText entryStyle() { return Label(12.f, COLOR_WHITE).WithTEColors(PanelDark(), COLOR_WHITE); }
  static void button(IGraphics& g, const IRECT& area, const char* label, bool over) {
    g.FillRoundRect(over ? Red() : ButtonFill(), area, corner);
    g.DrawRoundRect(Red(), area, corner);
    g.DrawText(Label(11.f, over ? COLOR_BLACK : COLOR_WHITE, EAlign::Center), label, area);
  }
  IRECT panel() const { return mRECT.GetCentredInside(500, 20 + 58 + visible * rowHeight + 12 + 32 + 20); }
  IRECT inner() const { return panel().GetPadded(-20.f); }
  IRECT list() const { return IRECT(inner().L, inner().T + 58, inner().R, inner().T + 58 + visible * rowHeight); }
  IRECT row(int i) const { return IRECT(list().L, list().T + i * rowHeight, list().R - 8, list().T + (i + 1) * rowHeight); }
  IRECT remove(int i) const { return row(i).GetFromRight(28); }
  IRECT choice() const { return IRECT(inner().R - 190, inner().T, inner().R, inner().T + 28); }
  IRECT entry() const { return IRECT(inner().L, inner().B - 32, inner().R - 204, inner().B); }
  IRECT act() const { return IRECT(inner().R - 196, inner().B - 32, inner().R - 78, inner().B); }
  IRECT done() const { return IRECT(inner().R - 70, inner().B - 32, inner().R, inner().B); }
  int at(float x, float y) const {
    if (entry().Contains(x, y)) return Entry;
    if (act().Contains(x, y)) return Act;
    if (done().Contains(x, y)) return Done;
    if (!content_.choice.empty() && choice().Contains(x, y)) return Choice;
    for (int i = 0; i < visible && offset_ + i < static_cast<int>(content_.rows.size()); i++) if (row(i).Contains(x, y)) return i;
    return Nothing;
  }

  Actions actions_;
  Content content_;
  IPopupMenu menu_;
  int offset_ = 0, over_ = Nothing;
  bool overRemove_ = false, naming_ = false;
};

}
