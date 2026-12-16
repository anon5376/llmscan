llmscan for Windows (portable build, unsigned)

Unzip anywhere you can write to, then:

  llmscan-app.exe    the desktop app (a window; or your web browser when the Microsoft
                     Edge WebView2 Runtime is not installed)
  llmscan.exe        the command line, e.g.  llmscan.exe --help   llmscan.exe app --browser

Everything runs on this computer. The app listens on 127.0.0.1 only and makes no network
requests; it does not download models. Windows SmartScreen may warn on first start because
the executables are not signed: choose "More info" then "Run anyway".

To remove it, delete this folder. Job records live in %USERPROFILE%\.llmscan and
%LOCALAPPDATA%\llmscan.
