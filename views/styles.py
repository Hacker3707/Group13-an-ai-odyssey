MAIN_STYLE = """
QWidget {
    background-color: #F5F8F5;
    color: #26382B;
    font-family: "Segoe UI";
    font-size: 13px;
}
#sidebar {
    background-color: #E2F0E4;
    border: none;
}
#logo {
    font-size: 19px;
    font-weight: bold;
    color: #34734B;
    padding: 4px 2px;
}
#menuButton, #subMenuButton {
    text-align: left;
    padding: 11px 12px;
    border: none;
    border-radius: 7px;
    color: #365B40;
    background: transparent;
}
#menuButton:hover, #subMenuButton:hover {
    background-color: #CDE6D1;
}
#menuButton:checked, #subMenuButton:checked {
    background-color: #CDE6D1;
    color: #28633B;
    font-weight: bold;
}
#subMenu {
    background: transparent;
}
#subMenuButton {
    padding-left: 10px;
    color: #54745C;
}
#menuButton:disabled {
    color: #91A295;
}
#version { color: #829487; }
#pageTitle {
    font-size: 25px;
    font-weight: bold;
    color: #294C34;
}
#description { color: #819087; }
#card {
    background-color: white;
    border: 1px solid #E2EAE3;
    border-radius: 12px;
}
#kpiTitle {
    color: #849389;
    font-size: 12px;
}
#kpiValue {
    color: #34734B;
    font-size: 23px;
    font-weight: bold;
}
#sectionTitle {
    font-size: 16px;
    font-weight: bold;
    color: #365B40;
}
#runButton {
    background-color: #4C9560;
    color: white;
    padding: 11px 20px;
    border: none;
    border-radius: 7px;
    font-weight: bold;
}
#runButton:hover { background-color: #367B4B; }
#runButton:disabled { background-color: #A9C7AF; }
QComboBox {
    background-color: white;
    border: 1px solid #DCE6DD;
    padding: 9px;
    border-radius: 6px;
}
QTextEdit {
    background-color: #FAFCFA;
    border: 1px solid #E5ECE6;
    border-radius: 7px;
    padding: 8px;
}
QTableWidget {
    background-color: white;
    alternate-background-color: #F2F8F3;
    border: 1px solid #E2EAE3;
    border-radius: 8px;
    gridline-color: #E8EFE9;
}
QHeaderView::section {
    background-color: #E6F1E7;
    color: #365B40;
    padding: 10px;
    border: none;
    font-weight: bold;
}
"""
